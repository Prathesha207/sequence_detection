"""sam3_identity.py - (8 Dec) keeps each object's identity over a video. The first time SAM 3 is sure of an object, its
segmented cut-out becomes its reference (DINOv3). On every later frame a mask is that object only if it LOOKS LIKE THE
FIRST REFERENCE (similarity >= MATCH, colour overlap >= COLOUR) and is closer to it than to any other object's
reference; each object takes at most one mask, whatever name SAM 3 gave it. Nothing similar = not found.
Objects that CHANGE by design (read from the SOP: what things go into, open / closed states) cannot be compared with
their first view: they take SAM 3's best mask among those no loose object holds. Used by sam3_test_gui.py.
Values measured on the box and packing hand labels (research/sam3_identity_study.py)."""
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import det_sam31 as S31
from prompt_to_detector import objects_from_prompt, state_pairs
from ref_identity import Look, sop_hosts

# ===== Configuration =====
CAND = 0.15           # a SAM 3 mask takes part from this score
REF = 0.5             # SAM 3 score needed to become an object's first reference
MATCH = 0.75          # similarity to the first reference needed to be that object
W_SAM, W_NEAR = 0.3, 0.2     # only to choose between masks that already passed
SAME = 0.8            # masks whose boxes overlap this much are one mask
COLOUR = 0.3          # colour overlap with the first reference needed (0 = off)
SIZE = 0.0            # mask area must stay within reference / SIZE .. reference x 2 (0 = off)
CROP = "mask"         # what DINOv3 sees: the cut-out ("mask") or the whole box ("box")


def cutout(frame, d):
    """the object alone: its box, everything outside its mask grey"""
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(p, np.int32) for p in d["polys"]], 255)
    x1, y1, x2, y2 = [int(v) for v in d["box"]]
    crop = frame[y1:y2 + 1, x1:x2 + 1].copy()
    crop[mask[y1:y2 + 1, x1:x2 + 1] == 0] = 127
    return crop


def colours(frame, d):
    """hue / saturation / brightness histogram of the mask's own pixels -> (histogram, mask area)"""
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(p, np.int32) for p in d["polys"]], 255)
    h = cv2.calcHist([cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)], [0, 1, 2], mask, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return h.ravel() / max(1.0, float(h.sum())), int((mask > 0).sum())


def changing_objects(sop):
    """objects whose look changes by design, read from the SOP: what things go into / onto, and open / closed states"""
    steps, per, labels = objects_from_prompt(sop)
    hosts = {h for hs in sop_hosts(steps, per).values() for h in hs}
    return hosts | {x for pair in state_pairs(labels) for x in pair}


class Identity:
    """update(frame, SAM 3 result) -> the same format, at most one mask per object, 'score' = look similarity"""

    def __init__(self, labels, save_to=None, match=MATCH, look=None, colour=COLOUR, size=SIZE, crop=CROP,
                 changing=()):
        self.labels = list(labels)
        self.pairs = state_pairs(self.labels)
        self.look = look or Look("dinov3")
        self.match, self.colour, self.size, self.crop = match, colour, size, crop
        self.changing = set(changing) & set(self.labels)
        self.first, self.last, self.paint = {}, {}, {}
        self.save_to = Path(save_to) if save_to else None

    def update(self, frame, found):
        cands = self._candidates(found)
        emb = self.look.emb(self.crops(frame, cands))
        for c in cands:
            c["paint"] = colours(frame, c)
        out = {label: [] for label in self.labels}
        taken = self._match(cands, emb, out)
        self._new_references(frame, cands, emb, out, taken)
        self._changing_take_the_rest(cands, out, taken)
        self._one_state(out)
        return out

    def _candidates(self, found):
        """every SAM 3 mask once, with the score each prompt gave it"""
        out = []
        every = sorted(((d["score"], label, d) for label, L in found.items() for d in L if d["score"] >= CAND),
                       key=lambda x: -x[0])
        for score, label, d in every:
            for c in out:
                if S31.iou(c["box"], d["box"]) >= SAME:
                    c["sam"][label] = max(score, c["sam"].get(label, 0.0))
                    break
            else:
                out.append({"box": d["box"], "polys": d["polys"], "sam": {label: score}})
        return [c for c in out if c["polys"] and min(c["box"][2] - c["box"][0], c["box"][3] - c["box"][1]) >= 4]

    def _near(self, label, box):
        a = self.last.get(label)
        if a is None:
            return 0.0
        dist = np.hypot((a[0] + a[2] - box[0] - box[2]) / 2, (a[1] + a[3] - box[1] - box[3]) / 2)
        return float(max(0.0, 1.0 - dist / max(1.0, np.hypot(a[2] - a[0], a[3] - a[1]))))

    def crops(self, frame, cands):
        if self.crop == "box":
            return [frame[int(c["box"][1]):int(c["box"][3]) + 1, int(c["box"][0]):int(c["box"][2]) + 1] for c in cands]
        return [cutout(frame, c) for c in cands]

    def _same_paint(self, o, c):
        """the optional colour and size checks against the first reference"""
        (h, area), (h0, area0) = c["paint"], self.paint[o]
        if self.colour and float(np.minimum(h, h0).sum()) < self.colour:
            return False
        return not self.size or area0 / self.size <= area <= 2 * area0

    def _closest_is_own(self, o, e):
        """no other object's reference is more like this mask (the object's other state does not count)"""
        mine = float(self.first[o] @ e)
        twins = {o} | {x for pair in self.pairs if o in pair for x in pair}
        return all(float(r @ e) <= mine for other, r in self.first.items() if other not in twins)

    def _match(self, cands, emb, out):
        """known objects against this frame's masks, one to one -> the masks used"""
        known = [label for label in self.labels if label in self.first and label not in self.changing]
        if not known or not cands:
            return set()
        sim = np.array([[float(self.first[o] @ e) for e in emb] for o in known])
        value = np.array([[sim[i, j] + W_SAM * c["sam"].get(o, 0.0) + W_NEAR * self._near(o, c["box"])
                           if sim[i, j] >= self.match and self._closest_is_own(o, emb[j])
                           and self._same_paint(o, c) else -1.0
                           for j, c in enumerate(cands)] for i, o in enumerate(known)])
        taken = set()
        for i, j in zip(*linear_sum_assignment(-value)):
            if value[i, j] < 0:
                continue
            o, c = known[i], cands[j]
            out[o] = [{"box": c["box"], "polys": c["polys"], "score": float(sim[i, j])}]
            self.last[o] = c["box"]
            taken.add(j)
        return taken

    def _new_references(self, frame, cands, emb, out, taken):
        """an object seen for the first time: SAM 3's best mask for it that no other object holds"""
        for o in self.labels:
            if o in self.first or o in self.changing:
                continue
            free = [(c["sam"].get(o, 0.0), j) for j, c in enumerate(cands) if j not in taken]
            score, j = max(free, default=(0.0, -1))
            if score < REF or max(cands[j]["sam"], key=cands[j]["sam"].get) != o:
                continue
            self.first[o], self.last[o], self.paint[o] = emb[j], cands[j]["box"], cands[j]["paint"]
            out[o] = [{"box": cands[j]["box"], "polys": cands[j]["polys"], "score": 1.0}]
            taken.add(j)
            if self.save_to:
                self.save_to.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.save_to / f"{o.replace(' ', '_')}.png"), cutout(frame, cands[j]))

    def _changing_take_the_rest(self, cands, out, taken):
        """a container / state object cannot be compared with its first view: SAM 3's best mask no loose object holds"""
        wanted = sorted(((c["sam"][o], o, j) for o in self.changing for j, c in enumerate(cands)
                         if c["sam"].get(o, 0.0) >= REF), key=lambda x: -x[0])
        for score, o, j in wanted:
            if not out[o] and j not in taken:
                out[o] = [{"box": cands[j]["box"], "polys": cands[j]["polys"], "score": score}]
                taken.add(j)

    def _one_state(self, out):
        """'open box' and 'closed box' are one physical thing: only the better-looking state on a frame"""
        for a, b in self.pairs:
            if out.get(a) and out.get(b):
                out[a if out[a][0]["score"] < out[b][0]["score"] else b] = []
