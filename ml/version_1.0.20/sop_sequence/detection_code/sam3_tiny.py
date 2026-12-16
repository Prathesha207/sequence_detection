"""sam3_tiny.py - (8 Dec) a TINY part (smaller than TINY of the frame) from SAM 3 + Qwen3-VL. Nothing here names a
product: words, hosts and places all come from the SOP and the video.
1. ON ITS SPOT   SAM 3, close view, finds it where it lay at the start (there is one: look-alikes elsewhere are not it)
2. WHERE IT WENT after it left, SAM 3 marks the look-alike spots on the parts things go into (from the SOP) and
                 Qwen3-VL, reading the whole SOP, says in which one the part now sits. Two answers at the same place
                 on that part fix the place. Write where it goes in the SOP and Qwen can use it.
3. SEEN THERE    drawn only on frames where SAM 3 sees it at that place; never guessed. Used by sam3_follow.py."""
import cv2
import numpy as np

import sam3_identity as SI
import sam3_words as W

# ===== Configuration =====
TINY = 0.001              # a part under this share of the frame gets the close view
HALF = 120                # half size of the close view, pixels
GOOD = 0.5                # SAM 3 score that counts
SAME_SPOT = 15            # px from the resting place
KEEP = 30                 # px: two places on the host this close are one place
ASK_EVERY = 0.5           # seconds between the frames Qwen is asked about
ASK_FOR = 20.0            # seconds after the part left its spot that are searched
MOST = 8                  # spots offered to Qwen, best SAM 3 score first
GONE = 3.0                # seconds without seeing it at the place: stop (the host may have turned)


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def wh(b):
    return np.array([b[2] - b[0], b[3] - b[1]])


def words_for(sop, label, labels):
    """the part's name and what the SOP says it looks like"""
    return list(dict.fromkeys([label] + W.sop_phrases(sop, labels)[label]))


def close(sam, frame, point, words, first):
    """part-sized SAM 3 hits in a close view around the point, one per place, best first"""
    h, w = frame.shape[:2]
    x = int(min(max(point[0] - HALF, 0), w - 2 * HALF))
    y = int(min(max(point[1] - HALF, 0), h - 2 * HALF))
    got = sam.detect(frame, {k: k for k in words}, [x, y, x + 2 * HALF, y + 2 * HALF])
    limit = 2.0 * max(wh(first))
    out = []
    for d in sorted((d for L in got.values() for d in L), key=lambda d: -d["score"]):
        if d["score"] >= GOOD and 6 <= max(wh(d["box"])) <= limit \
                and all(np.linalg.norm(centre(d["box"]) - centre(o["box"])) > 8 for o in out):
            out.append(d)
    return out


# ===== 1. On its spot =====
def on_spot(sam, results, label, words, log=print, tick=None):
    """draws the part wherever SAM 3 finds it at its starting place -> index of the last such frame, or None when the
    close view cannot see it even on the first frame (then its tracked boxes are left as they are)"""
    first = results[0][2][label][0]["box"]
    rest, last = centre(first), 0

    def there(jpg):
        return [d for d in close(sam, cv2.imdecode(jpg, 1), rest, words, first)
                if np.linalg.norm(centre(d["box"]) - rest) <= SAME_SPOT]

    if not there(results[0][1]):
        log(f"[tiny] {label}: not visible in the close view at the start - tracking kept as it is")
        return None
    for i, (_, jpg, found) in enumerate(results):
        on = there(jpg)
        found[label] = on[:1]
        last = i if on else last
        if tick:
            tick(i + 1, len(results))
    log(f"[tiny] {label}: seen on its spot until {results[last][0]:.1f} s")
    return last


# ===== 2. Where it went =====
def spots(sam, results, label, hosts, words, first, taken):
    """[(frame index, host, host box, [hits on it])] for the frames Qwen will be asked about"""
    out, due = [], results[taken][0] + ASK_EVERY
    for i in range(taken + 1, len(results)):
        seconds, jpg, found = results[i]
        if seconds > results[taken][0] + ASK_FOR:
            break
        here = [(h, found[h][0]["box"]) for h in hosts if h != label and found.get(h)]
        if seconds < due or not here:
            continue
        due = seconds + ASK_EVERY
        host, box = max(here, key=lambda x: np.prod(wh(x[1])))
        frame = cv2.imdecode(jpg, 1)
        hits = []
        for x in np.arange(box[0] + HALF * 0.75, box[2] + HALF * 0.5, HALF * 1.5):      # close views over the host
            for y in np.arange(box[1] + HALF * 0.75, box[3] + HALF * 0.5, HALF * 1.5):
                hits += [d for d in close(sam, frame, (x, y), words, first)
                         if box[0] <= centre(d["box"])[0] <= box[2] and box[1] <= centre(d["box"])[1] <= box[3]
                         and all(np.linalg.norm(centre(d["box"]) - centre(o["box"])) > 8 for o in hits)]
        if hits:
            out.append((i, host, box, sorted(hits, key=lambda d: -d["score"])[:MOST]))
    return out


def pictures(frame, hits, box):
    """(the host with numbered spots, each spot enlarged with its surroundings)"""
    view = frame.copy()
    for n, d in enumerate(hits, 1):
        a, b, c, e = map(int, d["box"])
        cv2.rectangle(view, (a - 2, b - 2), (c + 2, e + 2), (0, 0, 255), 1)
        cv2.putText(view, str(n), (c + 4, b + 4), 0, 0.7, (0, 0, 255), 2)      # beside, never over the spot
    x1, y1, x2, y2 = map(int, box)
    view = cv2.resize(view[max(0, y1 - 20):y2 + 20, max(0, x1 - 20):x2 + 20], None, fx=2, fy=2,
                      interpolation=cv2.INTER_CUBIC)
    tiles = []
    for n, d in enumerate(hits, 1):
        cx, cy = centre(d["box"]).astype(int)
        crop = frame[max(0, cy - 50):cy + 50, max(0, cx - 50):cx + 50]
        tile = cv2.copyMakeBorder(cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC), 30, 4, 4, 4,
                                  cv2.BORDER_CONSTANT, value=(40, 40, 40))
        cv2.putText(tile, str(n), (10, 22), 0, 0.7, (255, 255, 255), 2)
        tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    return view, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])


def prompt(sop, label, host, n):
    return (f"A worker follows this procedure:\n{sop.strip()}\n\nThe worker has taken the {label} from where it lay. "
            f"Image 1 shows the {host} with {n} spots numbered 1 to {n}; image 2 shows each spot enlarged, in the middle "
            f"of its picture. Many spots are only parts of the {host} that resemble a {label} (openings, marks, pins), "
            f"and the {label} may not be there at all yet.\nUsing what the procedure says about where the {label} goes: "
            f"is the {label} itself now sitting at one of these spots? An empty place for it is NOT the {label}. Answer "
            'its number, or 0.\nAnswer with JSON only: [{"why": "<what you see>", "number": 0}]')


def where_it_went(results, label, sop, seen, ask, log=print):
    """-> (host, place relative to the host's box, frame index of the first agreeing answer) or None"""
    import describe_detect as D
    answers = []
    for i, host, box, hits in seen:
        got = D._json_list(ask(pictures(cv2.imdecode(results[i][1], 1), hits, box), prompt(sop, label, host, len(hits))))
        n = int(got[0].get("number") or 0) if got else 0
        if not 0 < n <= len(hits):
            continue
        place = (centre(hits[n - 1]["box"]) - box[:2]) / wh(box)
        log(f"[tiny] {label}: seen in the {host}? yes at {results[i][0]:.1f} s")
        for j, h2, p2 in answers:
            if h2 == host and np.linalg.norm((place - p2) * wh(box)) <= KEEP:
                return host, (place + p2) / 2, j
        answers.append((i, host, place))
    return None


# ===== 3. Seen there =====
def seen_there(sam, results, label, words, first, host, place, start, log=print):
    """draws it on the frames around the agreeing answers on which SAM 3 sees it at that place"""
    count = 0
    for step in (1, -1):                                   # forwards from the first answer, then backwards
        i, last = start if step > 0 else start - 1, results[start][0]
        while 0 <= i < len(results) and abs(results[i][0] - last) <= GONE:
            seconds, jpg, found = results[i]
            if found.get(host) and not found.get(label):
                box = found[host][0]["box"]
                point = np.array(box[:2]) + place * wh(box)
                hit = [d for d in close(sam, cv2.imdecode(jpg, 1), point, words, first)
                       if np.linalg.norm(centre(d["box"]) - point) <= KEEP]
                if hit:
                    found[label] = [{**hit[0], "note": f"in {host} {hit[0]['score']:.2f}"}]
                    last, count = seconds, count + 1
            i += step
    log(f"[tiny] {label}: seen in the {host} on {count} frames")


# ===== The whole step =====
def find_tiny(load_sam, drop_sam, results, sop, ask, log=print, tick=None):
    """every part that is tiny on the first frame; SAM 3 and Qwen3-VL (ask) take the GPU in turn"""
    if not results:
        return results
    h, w = cv2.imdecode(results[0][1], 1).shape[:2]
    labels = list(results[0][2])
    small = [x for x in labels if results[0][2][x] and np.prod(wh(results[0][2][x][0]["box"])) < TINY * w * h]
    if not small:
        return results
    hosts = SI.changing_objects(sop)
    sam, jobs = load_sam(), {}
    for label in small:
        words = words_for(sop, label, labels)
        first = results[0][2][label][0]["box"]
        log(f"[tiny] {label}: first box {wh(first).astype(int).tolist()} px, frame {w} x {h}")
        taken = on_spot(sam, results, label, words, log, tick)
        if taken is None:
            continue
        jobs[label] = (words, first, spots(sam, results, label, hosts, words, first, taken))
    sam = None
    drop_sam()
    small = list(jobs)
    if not small:
        return results
    import describe_detect as D
    try:
        places = {x: where_it_went(results, x, sop, jobs[x][2], ask, log) for x in small}
    finally:
        D.qwen_free()
    if any(places.values()):
        sam = load_sam()
        for label, found in places.items():
            if found:
                seen_there(sam, results, label, jobs[label][0], jobs[label][1], *found, log=log)
        sam = None
        drop_sam()
    for label, found in places.items():
        if not found:
            log(f"[tiny] {label}: no two answers agreed on where it went - not drawn after leaving its spot")
    return results
