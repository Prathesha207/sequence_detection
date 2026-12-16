"""sam3_words.py - (8 Dec) better search words for SAM 3, made from the SOP prompt and the video, with no labelling.
Candidates per object: its name; the SOP's own description of it ("the gold AA battery"); colour + noun and the noun
alone; short phrases Qwen3-VL writes from the video. SAM 3 tries them all on frames spread over the video. A name that
already works is KEPT; only a failing one is replaced, by a wording that reaches GOOD on enough frames without landing
on another object's mask. Nothing passes = the name stays and the object is reported as not found.
Used by sam3_test_gui.py ("Find better words")."""
import re

import cv2
import numpy as np

import det_sam31 as S31

# ===== Configuration =====
FRAMES = 20               # frames spread over the video that every wording is tried on
GOOD = 0.5                # SAM 3 score that counts as found
NEED = 3                  # a wording works when it is found on this many frames
SAME = 0.6                # two masks whose boxes overlap this much are the same thing
QWEN_FRAMES = (0.0, 0.35)     # where in the video Qwen3-VL looks
QWEN_PHRASES = 3
COLOUR_WORDS = ("black", "white", "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown", "grey",
                "gray", "silver", "gold", "golden", "transparent")
NOT_ADJECTIVES = {"the", "a", "an", "and", "of", "in", "on", "into", "onto", "to", "with", "its", "their", "this",
                  "operator", "worker", "person"}   # a description holding one of these is a sentence, not a look


def sample_times(duration, n=FRAMES):
    return [float(t) for t in (np.arange(n) + 0.5) * duration / n]


# ===== Candidates from the SOP =====
def sop_phrases(sop, labels):
    """{label: [wordings the prompt itself supports]}, most descriptive first"""
    text = re.sub(r"\([^)]*\)", " ", sop.lower())
    out = {}
    for label in labels:
        L = []
        name = r"[\s_-]+".join(map(re.escape, label.split()))
        before = re.findall(r"\b(?:the|a|an)\s+((?:[a-z-]+\s+){1,3}?)" + name + r"\b", text)
        others = {w for x in labels if x != label for w in x.split()} - set(label.split())
        before = [m.split() for m in before if not set(m.split()) & (NOT_ADJECTIVES | others)]
        adjectives = max(before, key=len) if before else []
        head = label.split()[-1]
        if adjectives:
            L.append(" ".join(adjectives + [label]))
            L += [f"{c} {head}" for c in adjectives if c in COLOUR_WORDS][:1]
        if head != label:
            L.append(head)
        out[label] = [w for w in dict.fromkeys(L) if w != label]
    return out


# ===== Candidates from Qwen3-VL =====
def qwen_prompt(sop, labels):
    return (f"In this video the operator follows this procedure:\n{sop.strip()}\n\n"
            "An object detector must find these objects in the image, but it does not know technical part names:\n"
            + "\n".join(f"- {x}" for x in labels) +
            f"\n\nFor EACH object write {QWEN_PHRASES} different short search phrases of 1 to 4 words, in plain everyday "
            "English that describes how it LOOKS (colour, shape, material, the everyday thing it resembles), as in "
            '"white paper cup" or "metal ring". Different objects must get different phrases.\n'
            'Answer with JSON only: [{"label": "<object name exactly as listed>", "phrases": ["...", "...", "..."]}]')


def qwen_phrases(frames, sop, labels, log=print):
    """{label: [phrases]} from Qwen3-VL on the given frames; the model is freed afterwards"""
    import describe_detect as D
    out = {x: [] for x in labels}
    try:
        for f in frames:
            for d in D._json_list(D.ask_qwen(f, qwen_prompt(sop, labels), max_new=900)):
                label = D._match(d.get("label", ""), labels)
                if label and isinstance(d.get("phrases"), list):
                    out[label] += [str(p).lower().strip() for p in d["phrases"] if 0 < len(str(p).split()) <= 5]
    finally:
        D.qwen_free()
    for x in labels:
        out[x] = [p for p in dict.fromkeys(out[x]) if p != x]
        log(f"[words] Qwen3-VL for '{x}': {', '.join(out[x]) or 'nothing'}")
    return out


# ===== Trying them with SAM 3 =====
def try_words(sam, frames, candidates, roi=None, tick=None):
    """{wording: [best detection (or None) on each frame]}"""
    words = list(dict.fromkeys(w for L in candidates.values() for w in L))
    seen = {w: [] for w in words}
    for i, f in enumerate(frames):
        found = sam.detect(f, {w: w for w in words}, roi)
        for w in words:
            seen[w].append(max(found.get(w) or [], key=lambda d: d["score"], default=None))
        if tick:
            tick(i + 1, len(frames))
    return seen


def hits(seen, word, held):
    """frames where the wording is found on a mask no other object holds -> (how many, mean score)"""
    scores = [d["score"] for k, d in enumerate(seen[word]) if d and d["score"] >= GOOD
              and all(S31.iou(d["box"], b) < SAME for b in held[k])]
    return len(scores), float(np.mean(scores)) if scores else 0.0


def choose(seen, candidates):
    """{label: (wording, frames found, "name" / "new" / "not found")}"""
    n = len(next(iter(seen.values()), []))
    held = [[] for _ in range(n)]                    # per frame: boxes that already belong to an object

    def hold(word):
        for k, d in enumerate(seen[word]):
            if d and d["score"] >= GOOD:
                held[k].append(d["box"])

    out = {}
    for label, L in candidates.items():              # L[0] is the name itself
        count = hits(seen, label, [[] for _ in range(n)])[0]
        if count >= NEED:
            out[label] = (label, count, "name")
            hold(label)
    waiting = [x for x in candidates if x not in out]
    while waiting:                                   # the strongest wording first, then the others see it as taken
        best = max(((hits(seen, w, held), x, w) for x in waiting for w in candidates[x]), key=lambda r: r[0])
        (count, _), label, word = best
        if count < NEED:
            break
        out[label] = (word, count, "new")
        hold(word)
        waiting.remove(label)
    for label in waiting:
        out[label] = (label, hits(seen, label, held)[0], "not found")
    return {x: out[x] for x in candidates}


def sheet(frames, seen, chosen, path):
    """one picture per object: what its chosen wording boxes on its best frame, to check by eye"""
    tiles = []
    for label, (word, count, how) in chosen.items():
        k = max(range(len(frames)), key=lambda i: seen[word][i]["score"] if seen[word][i] else 0.0)
        d, f = seen[word][k], frames[k].copy()
        if d:
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), max(3, f.shape[1] // 300))
        f = cv2.resize(f, (480, int(480 * f.shape[0] / f.shape[1])))
        f = cv2.copyMakeBorder(f, 56, 4, 4, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        cv2.putText(f, f"{label}  [{how}]", (8, 22), 0, 0.6, (0, 255, 255), 1)
        cv2.putText(f, f"'{word}'  {count}/{len(frames)}  {d['score'] if d else 0:.2f}", (8, 46), 0, 0.55,
                    (255, 255, 255), 1)
        tiles.append(f)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


# ===== The whole step =====
def better_words(load_sam, frames, qwen_views, sop, labels, roi=None, use_qwen=True, log=print, tick=None):
    """-> (chosen, seen, sam). load_sam() is called after Qwen3-VL has left the GPU"""
    from_sop = sop_phrases(sop, labels)
    from_qwen = qwen_phrases(qwen_views, sop, labels, log) if use_qwen else {}
    candidates = {x: list(dict.fromkeys([x] + from_sop[x] + from_qwen.get(x, []))) for x in labels}
    sam = load_sam()
    seen = try_words(sam, frames, candidates, roi, tick)
    chosen = choose(seen, candidates)
    for x, (word, count, how) in chosen.items():
        log(f"[words] {x:18s} {how:9s} '{word}' found on {count}/{len(frames)} frames")
    return chosen, seen, sam
