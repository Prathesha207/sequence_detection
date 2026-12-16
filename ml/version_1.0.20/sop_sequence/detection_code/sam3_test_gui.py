"""sam3_test_gui.py - (8 Dec) a test window for SAM 3's text detection: give a video and the SOP prompt; the objects
are read from the prompt (prompt_to_detector, as Button 1 does) and SAM 3 looks for them through the video, showing
masks, boxes and scores. Nothing in the pipeline changes.
"Name parts and track" (sam3_follow.py) names all parts together on the first frame and follows them: use this one.
"Find better words" (sam3_words.py) replaces names SAM 3 does not understand with wordings made from the SOP and video.
ROI (optional): drag on the picture; SAM 3 then sees only that part, so small objects are larger.
Run: run_sam3_test.bat (sop_one env, facebook/sam3 from the local cache).
Optional: sam3_test_gui.py <video> <sop text file> [--run]   (opens filled in; --run presses Find)."""
import gc
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
from PIL import Image, ImageTk

import det_sam31 as S31
from prompt_to_detector import objects_from_prompt

# ===== Configuration =====
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "_sam3_test"
VIDEO = "C:/Users/sonar/Downloads/Assembling_box_top_angle_noraml.mp4"
SOP = ("Pack the Lenovo box. 1. Take the closed box and open it. 2. Put the mouse into the open box. "
       "3. Put the instruction card into the open box. 4. Put the pen marker into the open box. 5. Close the box.")
KEEP = 0.05                  # every candidate from this score is stored; the slider filters what is shown
NEED_GB = 2.5                # free GPU memory SAM 3 + DINOv3 need (measured 8 Dec)
NEED_WORDS_GB = 6.0          # free GPU memory Qwen3-VL-8B (4-bit) needs
IMAGES = (".jpg", ".jpeg", ".png", ".bmp")
COLOURS = [(0, 200, 255), (80, 220, 80), (255, 120, 60), (220, 80, 220), (60, 60, 255), (255, 220, 0),
           (0, 140, 255), (200, 200, 200), (150, 255, 200), (255, 150, 180)]


# ===== SAM 3 =====
class Sam3:
    """loaded once, kept: detect(frame, {label: text}, roi) -> {label: [{"box", "score", "polys"}]} in frame pixels"""

    def __init__(self, device="cuda"):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.proc = Sam3Processor.from_pretrained(S31.SAM3_ID)
        self.model = Sam3Model.from_pretrained(S31.SAM3_ID, torch_dtype=self.dtype).to(device).eval()

    def detect(self, frame, phrases, roi=None):
        x0, y0 = (roi[0], roi[1]) if roi else (0, 0)
        if roi:
            frame = frame[roi[1]:roi[3], roi[0]:roi[2]]
        img, hw = S31._rgb(frame)
        out = {}
        with self.torch.no_grad():
            ii = self.proc(images=img, return_tensors="pt").to(self.device)
            ve = self.model.get_vision_features(pixel_values=ii.pixel_values.to(self.dtype))
            size = ii.get("original_sizes").tolist()
            for label, text in phrases.items():
                ti = self.proc(text=text.lower(), return_tensors="pt").to(self.device)
                r = self.proc.post_process_instance_segmentation(
                    self.model(vision_embeds=ve, **ti), threshold=KEEP, mask_threshold=0.5, target_sizes=size)[0]
                found = []
                for box, score, mask in zip(r["boxes"], r["scores"], r["masks"]):
                    m = mask.cpu().numpy().astype(np.uint8)
                    polys = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    found.append({"box": S31._clip(box.float().cpu().tolist(), hw), "score": float(score),
                                  "polys": [p.reshape(-1, 2).tolist() for p in polys if len(p) >= 3]})
                out[label] = sorted(found, key=lambda d: -d["score"])[:S31.TOP_K]
        return shift(out, x0, y0) if roi else out


def shift(found, x0, y0):
    """results of a crop moved back into the whole frame"""
    for L in found.values():
        for d in L:
            d["box"] = [d["box"][0] + x0, d["box"][1] + y0, d["box"][2] + x0, d["box"][3] + y0]
            d["polys"] = [[[x + x0, y + y0] for x, y in p] for p in d["polys"]]
    return found


def with_roi(img, roi):
    """the picture with the region of interest outlined"""
    if not roi:
        return img
    img = img.copy()
    cv2.rectangle(img, (roi[0], roi[1]), (roi[2], roi[3]), (255, 255, 255), max(2, img.shape[1] // 400))
    return img


def parse_prompts(text):
    """one object per line: 'label' or 'label: words to search for'"""
    out = {}
    for line in text.splitlines():
        label, _, words = line.partition(":")
        if label.strip():
            out[label.strip()] = words.strip() or label.strip()
    return out


def draw(frame, found, colours, min_score, best_only):
    """the frame with each shown candidate's mask, box and score"""
    img, over = frame.copy(), frame.copy()
    shown = []
    for label, L in found.items():
        L = [d for d in L if d["score"] >= min_score]
        shown += [(label, d) for d in (L[:1] if best_only else L)]
    for label, d in shown:
        if d["polys"]:
            cv2.fillPoly(over, [np.array(p, np.int32) for p in d["polys"]], colours[label])
    img = cv2.addWeighted(over, 0.4, img, 0.6, 0)
    s = max(1.0, img.shape[1] / 900)
    for label, d in shown:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), colours[label], max(2, int(2 * s)))
        # a note = the position is worked out (in the fingers, placed), not seen: no score
        text = f"{label} ({d['note']})" if d.get("note") else f"{label} {d['score']:.2f}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, max(1, int(s)))
        y = max(h + 6, y1)
        cv2.rectangle(img, (x1, y - h - 6), (x1 + w + 6, y), colours[label], -1)
        cv2.putText(img, text, (x1 + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (0, 0, 0), max(1, int(s)))
    return img


# ===== Window =====
class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("SAM 3 detection test")
        self.root.geometry("1300x760")
        self.root.state("zoomed")                           # fill the screen: nothing hides behind the taskbar
        self.q = queue.Queue()
        self.sam = None
        self.results = []                                  # [(seconds, frame, found)]
        self.colours = {}
        self.at = 0
        self.busy = False
        self.roi = None                                     # [x1, y1, x2, y2] in frame pixels
        self.corner, self.base = None, None                 # corner: set while an ROI is being dragged
        self.stop = threading.Event()
        self._build()
        self._load_source(VIDEO if Path(VIDEO).is_file() else "")
        self.root.after(100, self._poll)

    def _build(self):
        left = ttk.Frame(self.root, padding=8)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Video or image").pack(anchor="w")
        row = ttk.Frame(left)
        row.pack(fill="x")
        self.path = ttk.Entry(row, width=38)
        self.path.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="...", width=3, command=self._browse).pack(side="left")
        ttk.Label(left, text="SOP prompt").pack(anchor="w", pady=(8, 0))
        self.sop = tk.Text(left, width=44, height=4, wrap="word")
        self.sop.pack(fill="x")
        self.sop.insert("1.0", SOP)
        row = ttk.Frame(left)
        row.pack(fill="x", pady=(8, 0))
        self.b_all = ttk.Button(row, text="Find objects in video", command=lambda: self._start(True))
        self.b_all.pack(side="left", fill="x", expand=True)
        ttk.Label(row, text=" per second").pack(side="left")
        self.rate = ttk.Spinbox(row, from_=0.2, to=10, increment=0.5, width=5)
        self.rate.set("1")
        self.rate.pack(side="left")
        ttk.Button(left, text="Stop", command=self.stop.set).pack(fill="x", pady=(4, 0))
        self.keep_id = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="keep identity with DINOv3 references",
                        variable=self.keep_id).pack(anchor="w")
        ttk.Label(left, text="Objects read from the prompt  (editable: label: words to search)"
                  ).pack(anchor="w", pady=(8, 0))
        self.prompts = tk.Text(left, width=44, height=6)
        self.prompts.pack(fill="x")
        self.sop_used = None                                # the prompt the object list was made from
        self.b_words = ttk.Button(left, text="Find better words (from prompt + video)", command=self._start_words)
        self.b_words.pack(fill="x", pady=(4, 0))
        self.b_follow = ttk.Button(left, text="Name parts and track (from the first frame)", command=self._start_follow)
        self.b_follow.pack(fill="x", pady=(4, 0))

        ttk.Label(left, text="Time in the video (s)").pack(anchor="w", pady=(8, 0))
        self.time = tk.DoubleVar(value=0.0)
        self.slider = tk.Scale(left, variable=self.time, orient="horizontal", resolution=0.1, from_=0, to=1,
                               command=lambda v: self._preview())
        self.slider.pack(fill="x")
        self.b_one = ttk.Button(left, text="Detect on this frame only", command=lambda: self._start(False))
        self.b_one.pack(fill="x", pady=(4, 0))

        ttk.Label(left, text="Show candidates with score at least").pack(anchor="w", pady=(10, 0))
        self.min_score = tk.DoubleVar(value=0.5)
        tk.Scale(left, variable=self.min_score, orient="horizontal", resolution=0.05, from_=KEEP, to=0.95,
                 command=lambda v: self._show()).pack(fill="x")
        self.best_only = tk.BooleanVar(value=True)
        ttk.Checkbutton(left, text="only the best box of each object", variable=self.best_only,
                        command=self._show).pack(anchor="w")

        self.table = ttk.Treeview(left, columns=("found", "score", "when"), height=7)
        for c, t, w in (("#0", "object", 120), ("found", "found in", 70), ("score", "score", 50), ("when", "seen from - to", 100)):
            self.table.heading(c, text=t)
            self.table.column(c, width=w, anchor="w")
        self.table.pack(fill="x", pady=(10, 0))
        ttk.Button(left, text="Save these results", command=self._save).pack(fill="x", pady=(6, 0))
        right = ttk.Frame(self.root, padding=(0, 8, 8, 8))
        right.pack(side="left", fill="both", expand=True)
        self.status = ttk.Label(right, text="Drag on the picture to draw the ROI (work area); it is optional.",
                                wraplength=800, justify="left")
        self.status.pack(side="top", anchor="w", pady=(0, 4))
        nav = ttk.Frame(right)
        nav.pack(side="top", fill="x", pady=(0, 4))
        ttk.Button(nav, text="◀ previous", command=lambda: self._step(-1)).pack(side="left")
        ttk.Button(nav, text="next ▶", command=lambda: self._step(1)).pack(side="left", padx=6)
        ttk.Button(nav, text="play / pause", command=self._play).pack(side="left")
        self.playing = False
        ttk.Button(nav, text="Clear ROI", command=self._roi_clear).pack(side="left", padx=(16, 0))
        self.where = ttk.Label(nav, text="")
        self.where.pack(side="left", padx=10)
        self.canvas = tk.Label(right, bg="#202020", cursor="crosshair", bd=0, padx=0, pady=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self._roi_press)
        self.canvas.bind("<B1-Motion>", self._roi_drag)
        self.canvas.bind("<ButtonRelease-1>", self._roi_release)
        self.root.bind("<Left>", lambda e: self._step(-1))
        self.root.bind("<Right>", lambda e: self._step(1))

    # ===== Source =====
    def _browse(self):
        p = filedialog.askopenfilename(filetypes=[("Video or image", "*.mp4 *.mov *.avi *.mkv *.jpg *.jpeg *.png *.bmp"),
                                                  ("All files", "*.*")])
        if p:
            self._load_source(p)

    def _load_source(self, p):
        self.path.delete(0, "end")
        self.path.insert(0, p)
        self.results = []
        self.roi = None
        self.slider.configure(to=max(0.1, round(self._duration(p) - 0.1, 1)))
        self.time.set(0.0)
        self._preview()

    @staticmethod
    def _duration(p):
        if not p or p.lower().endswith(IMAGES):
            return 0.0
        c = cv2.VideoCapture(p)
        return c.get(cv2.CAP_PROP_FRAME_COUNT) / (c.get(cv2.CAP_PROP_FPS) or 30.0)

    @staticmethod
    def _frame(p, t):
        if p.lower().endswith(IMAGES):
            return cv2.imread(p)
        c = cv2.VideoCapture(p)
        c.set(cv2.CAP_PROP_POS_FRAMES, int(t * (c.get(cv2.CAP_PROP_FPS) or 30.0)))
        ok, f = c.read()
        return f if ok else None

    def _preview(self):
        if self.busy or self.corner:
            return
        f = self._frame(self.path.get(), self.time.get()) if self.path.get() else None
        if f is not None:
            self.base = f
            self._put(with_roi(f, self.roi))
            self.where.configure(text=f"{self.time.get():.1f} s (not detected yet)")

    # ===== Region of interest =====
    def _roi_clear(self):
        self.roi = None
        if self.base is not None:
            self._put(self.base)
        self.status.configure(text="ROI cleared: the whole frame is searched.")

    def _pixel(self, e):
        """mouse position on the picture -> frame pixel (the picture sits in the middle of the area)"""
        s, w, h = self.shown
        x = (e.x - (self.canvas.winfo_width() - w) / 2) / s
        y = (e.y - (self.canvas.winfo_height() - h) / 2) / s
        return (int(min(max(x, 0), self.base.shape[1])), int(min(max(y, 0), self.base.shape[0])))

    def _box_to(self, e):
        x, y = self._pixel(e)
        a, b = self.corner
        return [min(a, x), min(b, y), max(a, x), max(b, y)]

    def _roi_press(self, e):
        if self.base is None:
            return
        if self.busy:                                       # a running search keeps its old area: stop it
            self.stop.set()
        self.playing = False
        self.corner = self._pixel(e)

    def _roi_drag(self, e):
        if self.corner:
            self._put(with_roi(self.base, self._box_to(e)))

    def _roi_release(self, e):
        if not self.corner:
            return
        r = self._box_to(e)
        self.corner = None
        if min(r[2] - r[0], r[3] - r[1]) < 32:              # a click, or too small to search
            self._put(with_roi(self.base, self.roi))
            return
        self.roi = r
        self._put(with_roi(self.base, r))
        self.status.configure(text=f"ROI set: {r[2] - r[0]} x {r[3] - r[1]} pixels. Now press Find (or Find better "
                                   "words); only this area is searched.")

    # ===== Detection =====
    def _objects(self):
        """the object list: made again from the SOP when the SOP changed, else as the user left it"""
        sop = self.sop.get("1.0", "end").strip()
        if sop != self.sop_used or not self.prompts.get("1.0", "end").strip():
            self.prompts.delete("1.0", "end")
            self.prompts.insert("1.0", "\n".join(objects_from_prompt(sop)[2]))
            self.sop_used = sop

    def _start(self, whole):
        if self.busy:
            return
        self._objects()
        p, phrases = self.path.get().strip(), parse_prompts(self.prompts.get("1.0", "end"))
        if not Path(p).is_file() or not phrases:
            messagebox.showwarning("SAM 3 test", "Choose a video and write the SOP (no object was read from it).")
            return
        if self.sam is None and not self._gpu_ok():
            return
        times = [self.time.get()]
        if whole and not p.lower().endswith(IMAGES):
            d, gap = self._duration(p), 1.0 / max(0.05, float(self.rate.get()))
            times = list(np.arange(gap / 2, d, gap))
        self.colours = {label: COLOURS[i % len(COLOURS)] for i, label in enumerate(phrases)}
        self.results, self.at, self.busy = [], 0, True
        self.stop.clear()
        for b in (self.b_one, self.b_all, self.b_words, self.b_follow):
            b.state(["disabled"])
        refs = OUT / "references" / f"{Path(p).stem}_{time.strftime('%d%b_%H%M%S')}"
        keep = refs if whole and self.keep_id.get() else None
        args = (p, times, phrases, keep, self.sop_used or "", self.roi)
        threading.Thread(target=self._work, args=args, daemon=True).start()

    def _gpu_ok(self, need=NEED_GB):
        import torch
        if not torch.cuda.is_available():
            messagebox.showerror("SAM 3 test", "No GPU found.")
            return False
        free = torch.cuda.mem_get_info()[0] / 1e9
        return free >= need or messagebox.askokcancel(
            "GPU is busy", f"Only {free:.1f} GB of GPU memory is free; this needs about {need} GB.\n\nSomething "
                           "else (detection, training, the app) is using it. Running now can make that job fail.\n\n"
                           "Continue anyway?")

    def _work(self, p, times, phrases, refs, sop, roi):
        try:
            if self.sam is None:
                self.q.put(("status", "Loading SAM 3 (first time only) ..."))
                self.sam = Sam3()
            ident = None
            if refs is not None:                            # a whole video: references from its first sightings
                from sam3_identity import Identity, changing_objects
                self.q.put(("status", "Loading DINOv3 ..."))
                ident = Identity(phrases, save_to=refs, changing=changing_objects(sop))
            t0 = time.time()
            for i, t in enumerate(times):
                if self.stop.is_set():
                    break
                f = self._frame(p, t)
                if f is None:
                    continue
                found = self.sam.detect(f, phrases, roi)
                self.q.put(("result", (t, f, ident.update(f, found) if ident else found)))
                self.q.put(("status", f"frame {i + 1}/{len(times)}  ({(time.time() - t0) / (i + 1):.1f} s per frame)"))
        except Exception as e:
            self.q.put(("error", f"{type(e).__name__}: {e}"))
        else:
            if refs is not None and refs.is_dir():
                self.q.put(("status", f"done; each object's reference cut-out is in {refs}"))
        self.q.put(("done", None))

    # ===== Better words =====
    def _start_words(self):
        if self.busy:
            return
        self.sop_used = None                                # always start again from the object names
        self._objects()
        p, labels = self.path.get().strip(), list(parse_prompts(self.prompts.get("1.0", "end")))
        if not Path(p).is_file() or p.lower().endswith(IMAGES) or not labels:
            messagebox.showwarning("SAM 3 test", "Choose a video and write the SOP (no object was read from it).")
            return
        if self.sam is not None:                            # Qwen3-VL needs the GPU to itself
            import torch
            self.sam.model.to("cpu")
            torch.cuda.empty_cache()
        if not self._gpu_ok(NEED_WORDS_GB):
            if self.sam is not None:
                self.sam.model.to(self.sam.device)
            return
        self.busy = True
        for b in (self.b_one, self.b_all, self.b_words, self.b_follow):
            b.state(["disabled"])
        threading.Thread(target=self._work_words, args=(p, labels, self.sop_used, self.roi), daemon=True).start()

    def _work_words(self, p, labels, sop, roi):
        try:
            import sam3_words as W
            d = self._duration(p)
            frames = [f for f in (self._frame(p, t) for t in W.sample_times(d)) if f is not None]
            views = [self._frame(p, d * x) for x in W.QWEN_FRAMES]

            def load():
                self.q.put(("status", "Loading SAM 3 ..."))
                if self.sam is None:
                    self.sam = Sam3()
                self.sam.model.to(self.sam.device)
                return self.sam

            self.q.put(("status", "Qwen3-VL is writing descriptions from the prompt and video ..."))
            chosen, seen, _ = W.better_words(
                load, frames, views, sop, labels, roi,
                tick=lambda i, n: self.q.put(("status", f"SAM 3 is trying the wordings: frame {i}/{n}")))
            OUT.mkdir(parents=True, exist_ok=True)
            picture = OUT / f"words_{Path(p).stem}_{time.strftime('%d%b_%H%M%S')}.jpg"
            W.sheet(frames, seen, chosen, picture)
            self.q.put(("words", (chosen, picture)))
        except Exception as e:
            self.q.put(("error", f"{type(e).__name__}: {e}"))
        self.q.put(("done", None))

    def _use_words(self, chosen, picture):
        """the object list gets 'label: wording'; the picture shows what each wording boxes"""
        self.prompts.delete("1.0", "end")
        self.prompts.insert("1.0", "\n".join(x if w == x else f"{x}: {w}" for x, (w, _, _) in chosen.items()))
        new = [x for x, c in chosen.items() if c[2] == "new"]
        lost = [x for x, c in chosen.items() if c[2] == "not found"]
        self.status.configure(text=f"New words for: {', '.join(new) or 'none'}. Not found: {', '.join(lost) or 'none'}. "
                                   f"CHECK the picture, then press Find. ({picture.name})")
        os.startfile(picture)

    # ===== Name all parts together, then follow them =====
    def _start_follow(self):
        if self.busy:
            return
        self._objects()
        p, labels = self.path.get().strip(), list(parse_prompts(self.prompts.get("1.0", "end")))
        if not Path(p).is_file() or p.lower().endswith(IMAGES) or not labels:
            messagebox.showwarning("SAM 3 test", "Choose a video and write the SOP (no object was read from it).")
            return
        self._drop_sam()                                    # the three models take the GPU in turn
        if not self._gpu_ok(NEED_WORDS_GB):
            return
        self.colours = {label: COLOURS[i % len(COLOURS)] for i, label in enumerate(labels)}
        self.results, self.at, self.busy = [], 0, True
        self.stop.clear()
        for b in (self.b_one, self.b_all, self.b_words, self.b_follow):
            b.state(["disabled"])
        args = (p, labels, self.sop.get("1.0", "end").strip(), self.roi)
        threading.Thread(target=self._work_follow, args=args, daemon=True).start()

    def _drop_sam(self):
        if self.sam is not None:
            import torch
            self.sam = None
            gc.collect()
            torch.cuda.empty_cache()

    def _work_follow(self, p, labels, sop, roi):
        try:
            import sam3_follow as F

            def load():
                self.sam = Sam3()
                return self.sam

            results, named, view = F.run(p, sop, labels, load, self._drop_sam, roi, stop=self.stop,
                                         status=lambda t: self.q.put(("status", t)))
            OUT.mkdir(parents=True, exist_ok=True)
            picture = OUT / f"named_{Path(p).stem}_{time.strftime('%d%b_%H%M%S')}.jpg"
            cv2.imwrite(str(picture), view)
            self.q.put(("followed", (results, [x for x in labels if x not in named])))
        except Exception as e:
            self.q.put(("error", f"{type(e).__name__}: {e}"))
        self.q.put(("done", None))

    def _use_followed(self, results, missing):
        self.results, self.at = results, 0
        self.min_score.set(KEEP)                            # the check inside already decided what is shown
        self.status.configure(text=f"{len(results)} frames. Press play. Not found on the first frame: "
                                   f"{', '.join(missing) or 'none'}. A part with no box is hidden or lost.")
        self._show()

    def _poll(self):
        while not self.q.empty():
            kind, value = self.q.get()
            if kind == "status":
                self.status.configure(text=value)
            elif kind == "error":
                self.status.configure(text=value[:400])
                messagebox.showerror("SAM 3 test", value[:600])
            elif kind == "followed":
                self._use_followed(*value)
            elif kind == "words":
                self._use_words(*value)
            elif kind == "result":
                self.results.append(value)
                self.at = len(self.results) - 1
                self._show()
            else:
                self.busy = False
                for b in (self.b_one, self.b_all, self.b_words, self.b_follow):
                    b.state(["!disabled"])
        self.root.after(100, self._poll)

    # ===== Results =====
    def _step(self, d):
        if self.results:
            self.at = (self.at + d) % len(self.results)
            self._show()

    def _play(self):
        self.playing = not self.playing
        self._tick()

    def _tick(self):
        if self.playing and self.results:
            self._step(1)
            self.root.after(400, self._tick)

    def _show(self):
        if not self.results or self.corner:
            return
        t, f, found = self.results[self.at]
        f = self._picture(f)
        self.base = f
        self._put(with_roi(draw(f, found, self.colours, self.min_score.get(), self.best_only.get()), self.roi))
        self.where.configure(text=f"{t:.1f} s   ({self.at + 1} of {len(self.results)} detected frames)")
        self._summary()

    def _summary(self):
        """per object: in how many detected frames it passes the score, and the median best score"""
        self.table.delete(*self.table.get_children())
        for label in self.colours:
            best = [max((d["score"] for d in r[2].get(label, [])), default=0.0) for r in self.results]
            ok = [s for s in best if s >= self.min_score.get()]
            at = [r[0] for r, s in zip(self.results, best) if s >= self.min_score.get()]
            self.table.insert("", "end", text=label, values=(f"{len(ok)}/{len(best)}",
                                                             f"{np.median(ok):.2f}" if ok else "-",
                                                             f"{min(at):.0f} - {max(at):.0f} s" if at else "-"))

    @staticmethod
    def _picture(f):
        """tracked results keep their frames as jpg bytes"""
        return cv2.imdecode(f, 1) if f.ndim < 3 else f

    def _put(self, img):
        w, h = max(200, self.canvas.winfo_width()), max(200, self.canvas.winfo_height())
        s = min(w / img.shape[1], h / img.shape[0])
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
        self.shown = (s, img.shape[1], img.shape[0])
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.canvas.configure(image=self.photo)

    def _save(self):
        if not self.results:
            messagebox.showinfo("SAM 3 test", "Detect something first.")
            return
        d = OUT / f"{Path(self.path.get()).stem}_{time.strftime('%d%b_%H%M%S')}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for t, f, found in self.results:
            f = self._picture(f)
            cv2.imwrite(str(d / f"{t:07.2f}s.jpg"), draw(f, found, self.colours, self.min_score.get(),
                                                         self.best_only.get()))
            rows.append({"seconds": round(t, 2), "objects": {k: [{"box": x["box"], "score": x["score"]} for x in v]
                                                             for k, v in found.items()}})
        (d / "results.json").write_text(json.dumps({"prompts": parse_prompts(self.prompts.get("1.0", "end")),
                                                    "roi": self.roi, "frames": rows}, indent=1), encoding="utf-8")
        self.status.configure(text=f"saved to {d}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--run"]
    if len(args) > 1:
        VIDEO, SOP = args[0], Path(args[1]).read_text(encoding="utf-8").strip()
    window = App()
    window._objects()
    if "--run" in sys.argv:
        window.root.after(1500, lambda: window._start(True))
    window.root.mainloop()
