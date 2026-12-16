"""step_times_v2.py - (16 Dec) each SOP step's START and END on the GOOD video from hands + learnt places, no labels:
the research timing v2 (research/step_timing/find_step_times2.py, frozen baseline), with the step table taken from
the SOP instead of written by hand. Used by train_sequence.py stage 7 (the action model is trained on these times).

  step table   per step (moved part, receiver): the part = the object the step's text is about, the receiver = the
               other object it names; an open / close step = a STATE step (no part; its receiver = the object, its
               two state classes - 'open box' / 'close box' - one object)
  hands        MediaPipe at the record's frames: wrist, pinch (thumb + index tip), box; two hand IDs kept by the
               nearest wrist frame to frame (16 Dec: by place, not by MediaPipe's left / right label - it flips)
  start        a pinch enters the part's starting PLACE (its box in the first PLACE_S) and the place is empty after
  end          the carrying hand's LAST frame in the work zone before the next step's pickup (no next pickup: its
               first departure lasting LAST_S); a held receiver's zone = its box + the other hand, a resting one's =
               its inner core; a state step ends just before its receiver moves as a whole (else all hands left)
               (16 Dec) an open / close step takes the detector's state change (the automatic label) instead
A step it cannot time keeps the package's automatic label (label_gui.suggest). Never fatal: on any error the
caller falls back to the automatic labels."""

# ============================== Config ==============================
import numpy as np

ENABLED = False                                                              # (16 Dec) OFF: live worse than the automatic times on the box
PAD = 0.15                                                                   # box padding (share of its size)
PLACE_S = 2.0                                                                # the first seconds: starting places
EMPTY_S = 1.0                                                                # place empty this long after the touch
CORE = 0.20                                                                  # core = box shrunk by this share per side
HELD = 0.5                                                                   # receiver under a hand this share: held
TRANS = 0.10                                                                 # whole-receiver move (share of its size)
MAX_JUMP = 0.35                                                              # wrist jump beyond this x width: new hand
KEEP_S = 1.0                                                                 # a lost hand keeps its ID this long
LAST_S, DWELL_S = 0.5, 0.25                                                  # last release / dwell in the zone
SMOOTH_S = 0.2                                                               # in / out of the zone: majority over this
STATE_FROM_DETECTOR = True                                                   # open / close steps: the detector's change


# ============================== Geometry ==============================
def pad(b):
    """a box grown by PAD per side"""
    px, py = (b[2] - b[0]) * PAD, (b[3] - b[1]) * PAD
    return [b[0] - px, b[1] - py, b[2] + px, b[3] + py]


def shrink(b, s):
    """a box shrunk by share s per side"""
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] + s * w, b[1] + s * h, b[2] - s * w, b[3] - s * h]


def inside(p, b):
    """point p in box b"""
    return b is not None and b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def iou(a, b):
    """intersection over union of two boxes"""
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


# ============================== Step table from the SOP ==============================
def state_pairs(E, classes):
    """two classes of one object in two states ('open box' / 'close box': same head word, open vs closed word) ->
    {class: object name}"""
    out = {}
    for a in classes:
        for b in classes:
            wa, wb = set(E.semantic_events__words(a)), set(E.semantic_events__words(b))
            if a < b and E._head(a) == E._head(b) and (wa & E.OPEN_W and wb & E.CLOSED_W or
                                                        wb & E.OPEN_W and wa & E.CLOSED_W):
                out[a] = out[b] = E._head(a)
    return out


def step_table(E, spec, classes):
    """{step id: (moved part or None, receiver)} - only steps with a receiver; -> (table, merge {class: object})"""
    merge = state_pairs(E, classes)
    obj = lambda c: merge.get(c, c)                                          # noqa: E731
    table = {}
    for s in spec["steps"]:
        rs = E.object_actions_roles(s, classes)
        text = " ".join(str(s.get(k) or "") for k in ("text", "action_query"))
        prim = E.semantic_events_primitive(text, classes)
        if prim in ("open", "close") and rs:                                 # a state step: the object itself
            table[s["id"]] = (None, obj(rs[0]))
        elif len(rs) >= 2 and obj(rs[0]) != obj(rs[1]):
            table[s["id"]] = (rs[0], obj(rs[1]))
    return table, merge


# ============================== Signals from the record ==============================
def boxes(L):
    """per record frame {class: box} (the detector's first box of each class)"""
    out = []
    for ds in L["dets"]:
        r = {}
        for d in ds:
            r.setdefault(str(d[0]), list(map(float, d[1][:4])))
        out.append(r)
    return out


def hands(E, video, L, log):
    """MediaPipe at each record frame -> [[{'lr', 'wrist', 'pinch', 'box'}] (<= 2, in the record's pixels)]"""
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    log(f"  [v2 timing] hands over {len(L['t'])} frames ...")
    out, fi = [], 0
    for tk in L["t"]:
        want = int(round(float(tk) * fps))
        while fi < want and cap.grab():
            fi += 1
        ok, fr = cap.read()
        fi += 1
        if not ok:
            out.append([])
            continue
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        k = float(L.get("W0") or w) / w
        s = min(1.0, E.MAX_SIDE / max(h, w))
        im = cv2.resize(rgb, (int(w * s), int(h * s))) if s < 1 else rgb   # as research v2 (default INTER_LINEAR)
        res = E._landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
        fr_h = []
        for lms, hd in zip(res.hand_landmarks or [], res.handedness or []):
            xs, ys = np.array([p.x for p in lms]) * w * k, np.array([p.y for p in lms]) * h * k
            fr_h.append({"lr": hd[0].category_name, "score": float(hd[0].score), "wrist": [float(xs[0]), float(ys[0])],
                         "pinch": [float((xs[4] + xs[8]) / 2), float((ys[4] + ys[8]) / 2)],
                         "box": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]})
        out.append(sorted(fr_h, key=lambda x: -x["score"])[:2])
    cap.release()
    return out


def tracks(rec, merge):
    """per object (state classes merged): box per frame, median of 5 frames, last-known carried"""
    names = {merge.get(c, c) for r in rec for c in r}
    out = {}
    for nm in names:
        raw = []
        for r in rec:
            bs = [b for c, b in r.items() if merge.get(c, c) == nm]
            raw.append(np.mean(bs, axis=0) if bs else None)
        seen = [i for i, b in enumerate(raw) if b is not None]
        sm, last = [], None
        for i in range(len(rec)):
            near = [raw[j] for j in seen if abs(j - i) <= 2]
            if near:
                last = np.median(near, axis=0)
            sm.append(None if last is None else list(last))
        out[nm] = sm
    return out


def identify(H, t, width):
    """two hand IDs (0, 1) per frame by nearest wrist; a hand not continued takes the ID last seen nearest to it (its
    left / right label only before either was seen)"""
    last, seen, out = {}, {}, []
    for i, fr in enumerate(H):
        ids = {}
        pairs = sorted(((np.hypot(*(np.subtract(h["wrist"], last[k]))), j, k) for j, h in enumerate(fr)
                        for k in last if t[i] - seen[k] <= KEEP_S), key=lambda x: x[0])
        used_h, used_k = set(), set()
        for d, j, k in pairs:
            if j in used_h or k in used_k or d > MAX_JUMP * width:
                continue
            ids[j] = k
            used_h.add(j)
            used_k.add(k)
        for j, h in enumerate(fr):
            if j in ids:
                continue
            # (16 Dec) a hand not continued: the free ID whose LAST wrist is nearest - by place, not by MediaPipe's
            # left / right label (it flips: both hands 'Left' on the box at 23 s -> step 4 ran 5 s too long); the
            # label only when neither ID was seen yet
            cand = [k for k in (0, 1) if k not in used_k]
            if not cand:
                continue
            seen_c = [k for k in cand if k in last]
            new_c = [k for k in cand if k not in last]
            near = min(seen_c, key=lambda q: np.hypot(*np.subtract(h["wrist"], last[q]))) if seen_c else None
            if near is not None and (not new_c or np.hypot(*np.subtract(h["wrist"], last[near])) <= MAX_JUMP * width):
                k = near                                    # where a known hand was last
            elif new_c and seen_c:
                k = new_c[0]                                # far from every known hand: the other hand
            elif not seen_c:
                pref = 0 if h["lr"] == "Left" else 1
                k = pref if pref in cand else cand[0]
            ids[j] = k
            used_k.add(k)
        row = {}
        for j, k in ids.items():
            row[k] = fr[j]
            last[k] = fr[j]["wrist"]
            seen[k] = t[i]
        out.append(row)
    return out


# ============================== Step times ==============================
def find(rec, H, t, steps, merge):
    """the v2 rules -> (start, end, why) per step id (None: not timed)"""
    n = len(rec)
    dt = float(np.median(np.diff(t)))
    width = max([b[2] for r in rec for b in r.values()] or [1.0])
    ID = identify(H, t, width)
    T = tracks(rec, merge)
    place = {}
    for a, _ in steps.values():
        if a:
            bs = [r[a] for r, tt in zip(rec, t) if tt < PLACE_S and a in r]
            place[a] = pad(list(np.median(bs, axis=0))) if bs else None

    def rbox(recv, i):
        return T.get(recv, [None] * n)[i]

    def held(recv):
        c = [any(iou(h["box"], rbox(recv, i)) > 0 for h in ID[i].values()) for i in range(n) if rbox(recv, i)]
        return np.mean(c) >= HELD if c else False

    def zone(recv, i, carry):
        b = rbox(recv, i)
        if b is None:
            return None
        if not HELD_[recv]:
            return shrink(b, CORE)
        z = pad(b)
        for k, h in ID[i].items():
            if k != carry and iou(h["box"], z) > 0:
                z = [min(z[0], h["box"][0]), min(z[1], h["box"][1]), max(z[2], h["box"][2]), max(z[3], h["box"][3])]
        return z

    def in_zone(recv, i, carry):
        h = ID[i].get(carry)
        return h is not None and inside(h["pinch"], zone(recv, i, carry))

    def pickup(a, after):
        pl = place.get(a)
        if pl is None:
            return None
        for i in range(n):
            if t[i] <= after:
                continue
            ks = [k for k, h in ID[i].items() if inside(h["pinch"], pl)]
            if not ks:
                continue
            for j in range(i, n):
                if t[j] > t[i] + 4.0:
                    break
                win = [x for x in range(j, n) if t[x] < t[j] + EMPTY_S]
                if all(not (a in rec[x] and iou(rec[x][a], pl) > 0.3) for x in win):
                    return i, ks[0]
        return None

    def end_place(recv, i0, carry, bound):
        # (16 Dec) in / out of the zone as the MAJORITY over SMOOTH_S: one stray hand frame (box, 30 fps: a single
        # detection at 20.4 s split the hand's departure into 0.2 + 0.37 s) must not restart the LAST_S departure
        raw = np.array([in_zone(recv, i, carry) for i in range(i0, n)], float)
        h = int(round(SMOOTH_S / (2 * dt)))
        inz = raw if h < 1 or not len(raw) else \
            np.array([raw[max(0, j - h):j + h + 1].mean() > 0.5 for j in range(len(raw))])
        last_in, out_n, dwell = None, 0, 0
        for i in range(i0, n):
            if bound is not None and t[i] > bound:
                break
            if inz[i - i0]:
                last_in, out_n, dwell = i, 0, dwell + 1
            elif last_in is not None:
                out_n += 1
                if bound is None and out_n * dt >= LAST_S and dwell * dt >= DWELL_S:
                    break
        return (float(t[last_in]), "last in zone" + (" before the next start" if bound is not None else
                                                     ", then left")) if last_in is not None else (None, "never in zone")

    def end_state(recv, i0):
        c = [None if rbox(recv, i) is None else np.array([(rbox(recv, i)[0] + rbox(recv, i)[2]) / 2,
                                                          (rbox(recv, i)[1] + rbox(recv, i)[3]) / 2]) for i in range(n)]
        w1 = max(1, int(round(1.0 / dt)))
        for i in range(i0, n - w1):
            b = rbox(recv, i)
            if b is None or c[i] is None or c[i + w1] is None:
                continue
            size = np.hypot(b[2] - b[0], b[3] - b[1])
            if np.linalg.norm(c[i + w1] - c[i]) > TRANS * size and \
                    (i + 2 * w1 >= n or c[i + 2 * w1] is None or np.linalg.norm(c[i + 2 * w1] - c[i]) > TRANS * size):
                return float(t[i]), "before the receiver moved as a whole"
        out_n = 0
        for i in range(i0, n):
            if any(inside(h["pinch"], pad(rbox(recv, i))) for h in ID[i].values() if rbox(recv, i)):
                out_n = 0
            else:
                out_n += 1
                if out_n * dt >= LAST_S:
                    return float(t[i - out_n + 1]), "every hand left"
        return float(t[-1]), "end of video"

    HELD_ = {r: held(r) for _, r in steps.values()}
    ids = sorted(steps, key=lambda s: (int(s) if str(s).isdigit() else 10 ** 6, str(s)))
    start, end, why = {}, {}, {}
    prev_start, prev_end = -1.0, -1.0
    for m, k in enumerate(ids):
        a, recv = steps[k]
        nxt = ids[m + 1] if m + 1 < len(ids) else None
        if a:
            pk = pickup(a, prev_start)
            if pk is None:
                start[k] = end[k] = None
                why[k] = "no pickup from its place"
                continue
            i0, carry = pk
            start[k] = float(t[i0])
            bound = None
            if nxt is not None and steps[nxt][0]:
                pk2 = pickup(steps[nxt][0], start[k])
                bound = float(t[pk2[0]]) if pk2 else None
            end[k], why[k] = end_place(recv, i0, carry, bound)
        else:                                                               # state step: after the previous step
            i0 = next((i for i in range(n) if t[i] > max(prev_end, prev_start) and rbox(recv, i)
                       and any(inside(h["pinch"], pad(rbox(recv, i))) for h in ID[i].values())), None)
            if i0 is None:
                start[k] = end[k] = None
                why[k] = "receiver never touched"
                continue
            start[k] = float(t[i0])
            if nxt is not None and steps[nxt][0]:                            # followed by a part step: bounded by it
                pk2 = pickup(steps[nxt][0], start[k])
                bound = float(t[pk2[0]]) if pk2 else None
                carry = next(k_ for k_, h in ID[i0].items() if inside(h["pinch"], pad(rbox(recv, i0))))
                end[k], why[k] = end_place(recv, i0, carry, bound)
            else:
                end[k], why[k] = end_state(recv, i0)
        prev_start, prev_end = start[k], end[k] if end[k] is not None else start[k]
    return start, end, why


# ============================== Labels for the action model ==============================
def labels(E, model, video, L, auto, log=print):
    """the v2 times as action-model labels ({step id: {'start', 'end'}}); a step v2 cannot time keeps its automatic
    label (auto); -> (labels, lines)"""
    classes = sorted({str(d[0]) for ds in L["dets"] for d in ds})
    steps, merge = step_table(E, model["spec"], classes)
    if not steps:
        return dict(auto), ["  [v2 timing] no step names a part and a receiver - automatic labels kept"]
    rec, t = boxes(L), np.asarray(L["t"], float)
    st, en, why = find(rec, hands(E, video, L, log), t, steps, merge)
    labs, lines = {}, ["  [v2 timing] step times from hands + places (research v2):"]
    for s in model["spec"]["steps"]:
        sid = s["id"]
        a, b = st.get(sid), en.get(sid)
        if STATE_FROM_DETECTOR and sid in steps and steps[sid][0] is None and sid in auto:
            # (16 Dec) an open / close step: done when the detector SEES the state change (open box appears), not when
            # the hand leaves the box before the next pickup (box: v2 3.8-9.4 s, open at ~7 s -> live 'step 2 before
            # step 1' on a good video)
            labs[sid] = auto[sid]
            lines.append(f"    step {sid}: state change {auto[sid]['start']:.1f}-{auto[sid]['end']:.1f}s (from the "
                         f"detector; v2 {'-' if a is None else f'{a:.1f}'}-{'-' if b is None else f'{b:.1f}'}s)")
        elif a is not None and b is not None and b > a:
            labs[sid] = {"start": round(a, 2), "end": round(b, 2)}
            lines.append(f"    step {sid}: {a:.1f}-{b:.1f}s ({why[sid]}; {steps[sid][0] or 'state'} -> {steps[sid][1]})")
        elif sid in auto:
            labs[sid] = auto[sid]
            r = why.get(sid) or "no part + receiver in its text"
            lines.append(f"    step {sid}: automatic label {auto[sid]['start']:.1f}-{auto[sid]['end']:.1f}s ({r})")
        else:
            lines.append(f"    step {sid}: not timed ({why.get(sid) or 'no part + receiver in its text'})")
    return labs, lines


def train(E, model, video, registry, log=print, check=None, kind="tcn", progress=None):
    """stage 7 with v2 times: the record, the automatic labels (fallback per step), the v2 labels -> the action
    model + its self-check -> the lines to show; None = not used here (the caller runs label_gui.auto_train)"""
    if not ENABLED:
        return None
    L = E.label_gui_record(model, video, registry, log, check, progress=progress)
    if not E.ambiguous_steps(model["spec"], L):
        return None                                                          # the pickups time every step
    auto = E.suggest(model, video, registry, log, check, L=L) or {}
    labs, lines = labels(E, model, video, L, auto, log)
    if all(labs[sid] is auto.get(sid) for sid in labs):
        return None                                                          # v2 timed nothing: automatic as before
    for ln in lines:
        log(ln)
    out = E.train(model, video, L, labs, log, kind=kind)
    return lines + out + E._self_check(model, video, L, log)
