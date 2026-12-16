"""
box_propagate.py - ONE box drawn on one frame -> SAM2 follows that object over the next / previous N frames, FAST.

Used by the detection window's Frames (edit) tab ("Propagate"). Fast because:
  - SAM2 is loaded ONCE (kept in this object) - small model by default (sam2_hiera_small, ~3x faster than large)
  - only the window of frames is given to SAM2 (N frames, hard-linked into a temp folder - no re-encoding)
  - one object only
It stops early when the object is lost or its mask size jumps (the same 0.35-2.5x rule as the track stage), so a
wrong box is not carried on.

    P = Propagator("small")
    out = P.run(image_paths, k, box, n=60, direction="forward")   # -> {"boxes": {frame: [x1,y1,x2,y2]}, "stopped": ..}
"""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import prompt_to_detector as P  # noqa: E402  (SAM_ROOT, SAM_CKPT, SAM_CFG)

CKPT = Path(P.SAM_CKPT).parent
MODELS = {   # name -> (config, checkpoint)
    "small": ("configs/sam2/sam2_hiera_s.yaml", CKPT / "sam2_hiera_small.pt"),
    "tiny": ("configs/sam2/sam2_hiera_t.yaml", CKPT / "sam2_hiera_tiny.pt"),
    "large": (P.SAM_CFG, Path(P.SAM_CKPT)),
}
SIZE_RANGE = (0.35, 2.5)          # mask area vs the LAST GOOD frame's: outside -> that frame skipped (a jump)
SEED_RANGE = (0.15, 6.0)          # mask area vs the drawn frame's: outside -> skipped (drifted to another object)
LOST_FRAC = 0.1                   # mask under 10 % of the drawn frame's = not seen on that frame
MIN_AREA = 6                      # ... or under 6 px
MAX_GAP = 30                      # this many unclear frames IN A ROW end the propagation (a hand over it is not):
#                                   the mouse screw is covered for 30 frames (6 s) and seen again after
NEAR_SEED = (0.5, 2.0)            # a size this close to the drawn frame's is never a 'jump'
SMALL_W = 960                     # frames given to SAM2 at this width (made once per dataset, boxes scaled back)
SMALL_PART_PX = 60                # a part smaller than this (shorter side, full frame) is tracked at FULL size


class Propagator:
    def __init__(self, model="small", log=print, async_load=False, offload=True, dtype="bf16", downscale=True,
                 max_gap=MAX_GAP):
        self.model, self.log, self.pred, self.downscale, self.max_gap = model, log, None, downscale, max_gap
        # measured on the mouse dataset (60 frames): async loading 2.5x SLOWER (its thread competes)
        self.async_load, self.offload, self.dtype = async_load, offload, dtype

    def load(self):
        """SAM2 video predictor, once"""
        if self.pred is not None:
            return self.pred
        cfg, ckpt = MODELS.get(self.model, MODELS["small"])
        sys.path.insert(0, str(P.SAM_ROOT))
        from sam2.build_sam import build_sam2_video_predictor
        t = time.time()
        self.pred = build_sam2_video_predictor(cfg, P.sam_file(ckpt), device="cuda")
        self.log(f"[propagate] SAM2 {Path(ckpt).stem} loaded in {time.time() - t:.1f} s (kept for the next ones)")
        return self.pred

    def small_frames(self, images, width=SMALL_W):
        """(27 Nov) a downscaled copy of the frames, made ONCE per dataset (next to them, in _prop_cache/): SAM2
        works at 1024 px anyway, and full-size frames cost decoding + mask upsampling on every frame.
        -> (small image paths, scale to multiply the boxes back by)"""
        import cv2
        src = Path(images[0]).parent
        cache = src.parent / "_prop_cache"
        cache.mkdir(exist_ok=True)
        im0 = cv2.imread(str(images[0]))
        scale = im0.shape[1] / float(width) if im0.shape[1] > width else 1.0
        if scale == 1.0:
            return list(images), 1.0
        out, made = [], 0
        for p in images:
            q = cache / (Path(p).stem + ".jpg")
            if not q.is_file() or q.stat().st_mtime < Path(p).stat().st_mtime:
                im = cv2.imread(str(p))
                cv2.imwrite(str(q), cv2.resize(im, (width, int(round(im.shape[0] / scale))),
                                                interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
                made += 1
            out.append(str(q))
        if made:
            self.log(f"[propagate] {made} frame(s) downscaled to {width} px once (kept in {cache.name}/)")
        return out, scale

    def run(self, images, k, box, n=60, direction="forward"):
        """images: every frame's jpg (in order); k: the frame the box is on; box: [x1, y1, x2, y2] image pixels.
        direction: forward / backward / both -> {"boxes": {frame: box}, "stopped": {direction: why}, "seconds"}"""
        import torch
        pred = self.load()
        t0 = time.time()
        out, stopped = {}, {}
        self.timing = {}
        small_part = min(box[2] - box[0], box[3] - box[1]) < SMALL_PART_PX   # (27 Nov) the screw, the wheel: full size
        images, scale = self.small_frames(images) if self.downscale and not small_part else (list(images), 1.0)
        self.timing["downscale"] = time.time() - t0
        box = [v / scale for v in box]
        dirs = ["forward", "backward"] if direction == "both" else [direction]
        for d in dirs:
            if d == "forward":
                idx = list(range(k, min(len(images), k + n + 1)))
            else:
                idx = list(range(max(0, k - n), k + 1))
            if len(idx) < 2:
                stopped[d] = "no frames that way"
                continue
            tmp = Path(tempfile.mkdtemp(prefix="prop_"))
            try:
                for j, i in enumerate(idx):                    # the window only, named 00000.jpg ... (SAM2's format)
                    dst = tmp / f"{j:05d}.jpg"
                    try:
                        os.link(images[i], dst)                # a hard link: no copy, no re-encoding
                    except OSError:
                        shutil.copy2(images[i], dst)
                start = idx.index(k)
                dt = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.dtype)
                with torch.inference_mode(), torch.autocast("cuda", dtype=dt or torch.float32, enabled=dt is not None):
                    t1 = time.time()
                    st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=self.offload,
                                         async_loading_frames=self.async_load)
                    self.timing["load_frames"] = self.timing.get("load_frames", 0) + time.time() - t1
                    t1 = time.time()
                    pred.add_new_points_or_box(st, frame_idx=start, obj_id=1, box=np.array(box, np.float32))
                    # (27 Nov) a bad frame is SKIPPED, not the end: a hand over the part for a moment is normal and
                    # SAM2's memory finds it again. Only MAX_GAP bad frames in a row end the propagation.
                    # 'lost' / 'size jumped' are judged against the part's OWN size (not a fixed pixel count - that
                    # stopped small parts like the screw after a few frames), the jump against its last good frame.
                    a0 = a_last = None
                    why, gap, skipped = f"reached {len(idx) - 1} frames", 0, 0
                    for fi, _, logits in pred.propagate_in_video(st, start_frame_idx=start, reverse=(d == "backward")):
                        m = logits[0, 0] > 0                   # stays on the GPU: area + box there, no full copy
                        area = int(m.sum())
                        if fi == start:
                            a0 = a_last = max(area, 1)
                            continue
                        bad = None
                        if area < max(MIN_AREA, LOST_FRAC * a0):
                            bad = "lost"
                        elif not SEED_RANGE[0] <= area / a0 <= SEED_RANGE[1] or (
                                not SIZE_RANGE[0] <= area / a_last <= SIZE_RANGE[1]
                                and not NEAR_SEED[0] <= area / a0 <= NEAR_SEED[1]):
                            # a jump from the last good frame counts only when the size is also not near the drawn
                            # one: back to full size after a half-covered stretch is the part, not another object
                            bad = f"size {area / a0:.1f}x"
                        if bad:
                            gap += 1
                            skipped += 1
                            if gap > self.max_gap:
                                why = (f"{bad} for {gap} frames in a row from frame {idx[fi - gap + 1] if d == 'forward' else idx[fi + gap - 1]}")
                                break
                            continue                           # this frame left unlabelled, keep following
                        gap, a_last = 0, area
                        rows = torch.nonzero(m.any(1)).flatten()
                        cols = torch.nonzero(m.any(0)).flatten()
                        out[idx[fi]] = [float(cols[0]), float(rows[0]), float(cols[-1]), float(rows[-1])]
                    if skipped:
                        why += f" ({skipped} unclear frame(s) skipped)"
                    self.timing["track"] = self.timing.get("track", 0) + time.time() - t1
                    pred.reset_state(st)
                stopped[d] = why
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        torch.cuda.empty_cache()
        out = {f: [round(v * scale, 1) for v in b] for f, b in out.items()}          # back to the frame's pixels
        return {"boxes": out, "stopped": stopped, "seconds": round(time.time() - t0, 1),
                "timing": {k: round(v, 1) for k, v in self.timing.items()}}

    def close(self):
        self.pred = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
