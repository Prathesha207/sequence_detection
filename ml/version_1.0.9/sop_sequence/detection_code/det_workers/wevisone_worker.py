"""wevisone_worker.py - Tencent WeVisOne-VL (Qwen3-VL based, Oct 2026; best open model in its paper on COCO / LVIS /
Dense200 / VisDrone small objects) detection for describe_detect.py. Runs in Desktop/WeVisOne-VL/.venv
(transformers 5.12). bf16; the 2B fits the 8 GB GPU.

    WeVisOne-VL\\.venv\\Scripts\\python.exe wevisone_worker.py --job job.json --out out.json [--model tencent/WeVisOne-VL-2B]
job.json = {"images": [paths], "categories": [phrases], "max_side": 1280}
out.json = {"<image path>": {"<phrase>": [[x1, y1, x2, y2, 1.0], ...]}, ...}   (written after every image)
"""
import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="tencent/WeVisOne-VL-2B")
    a = ap.parse_args()
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    from PIL import Image
    from wevisone_vl import WeVisOneVL
    from wevisone_vl.visualization import parse_predictions
    t0 = time.time()
    m = WeVisOneVL(a.model, backend="transformers", max_pixels=int(job.get("max_pixels", 2025 * 32 * 32)))
    print(f"[wevisone] {a.model} loaded in {time.time() - t0:.0f} s", flush=True)
    cats = job["categories"]
    out = {}
    for i, p in enumerate(job["images"]):
        t = time.time()
        img = Image.open(p).convert("RGB")
        W, H = img.size
        r = m.predict(img, task="detection", query=cats, decode_matting=False, max_new_tokens=1024)
        res = {}
        for c, L in parse_predictions(r.response, W, H).items():
            key = next((x for x in cats if x.lower() == c.lower().strip()), None)
            if key is None:
                continue
            res[key] = [list(map(float, d["coords"])) + [1.0] for d in L
                        if d.get("type") == "box" and len(d.get("coords", [])) == 4]
        out[p] = res
        Path(a.out).write_text(json.dumps(out), encoding="utf-8")
        print(f"[wevisone] frame {i + 1}/{len(job['images'])}  {time.time() - t:.1f} s  "
              + ", ".join(f"{c[:20]} {len(v)}" for c, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
