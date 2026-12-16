# Inference changes (`infer.run()`), 3 Dec

These are in `infer.py` and come with the next wheel (1.0.12). The 1.0.11 wheel does not have them yet.

In short: `run()` now gives you the finished frames. You no longer need `_draw_boxes()` or `merge_final()` in your
backend.

## The call

```python
infer.run(model_dir, inputs, stream=False, draw=False, on_frame=None, on_step=None, stop_event=None,
          name=None, fps=None, model=None, output_dir=None)
```

| Argument | What it is |
|---|---|
| `model_dir` | the package from training |
| `inputs` | a video path or list of paths, a camera (`"0"`), a stream URL, or your own BGR frames / `(frame, t)` pairs |
| `stream` | `True`: a generator, one dict per frame as it is processed |
| `draw` | `True`: every frame comes with `annotated_bgr`, and every result with `final_annotated_bgr` |
| `on_frame`, `on_step` | optional callbacks; they get the same frame dicts and step events as the stream |
| `stop_event` | a `threading.Event`; set it to stop. The current video still gets its verdict |
| `name`, `fps`, `model`, `output_dir` | optional: inspection name, fps of your own frames, a model in the package, where `result.json` goes |

**Removed:** `show`, `save_video`, `with_image`, `keep_frames`, `keep_loaded`. If you still pass them, they are
ignored and a note is printed; nothing breaks. The model always stays loaded between calls; `infer.release()` frees
the GPU.

## What is new

### 1. Each frame (`"type": "frame"`, and `on_frame`)

| Key | What it is |
|---|---|
| `image_bgr` | **new**: the original frame, full size. Always there, also when `run()` reads the video itself |
| `annotated_bgr` | **new** with `draw=True`: the original frame with the **boxes** (name + confidence) **and** the HUD (top status bar, step list) |
| `detections` | `[{"name", "conf", "box", "box_original", "model"}]` |
| `box_original` | `[x1, y1, x2, y2]` in the pixels of `image_bgr`; draw it straight on your frame |
| `box` | the same box in the smaller analysed frame (`frame_size`); you normally do not need it |

### 2. Each result (`"type": "result"`, and `results[i]` in the return value)

| Key | What it is |
|---|---|
| `final_annotated_bgr` | **new** with `draw=True`: the final verdict card (FINAL: NORMAL / ANOMALY / UNCERTAIN, each step's status, the findings) drawn over the last frame |
| `final` | **new**: the last frame's live state: `state`, `status`, `status_color`, `steps_done`, `steps_total`, `order_done`, `sequence`, `doing`, `taken`, `taken_back`, `pending`, `warnings`, `detections`, `t` |
| `state`, `status_color`, `order_done`, `steps_done`, `steps_total` | **new**: the same values at the top level of the result |
| `detections` | **new**: the last frame's boxes |
| `verdict`, `sequence`, `steps`, `anomalies`, `status_bar`, `events`, `frames` | as before |

Two keys have the same name in a frame and in a result but mean different things:
- `status`: in a frame, the live state; in a result, `ok` / `error` / `failed` (did the run work).
- `sequence`: in a frame, the step list for display; in a result, the step ids in the order they were done.

Use `final["status"]` and `final["sequence"]` for the last frame's values.

### 3. Helper

`infer.draw_boxes(frame_bgr, detections)` draws only the boxes, no HUD, if you want your own overlay.

## What to change in your backend

**Stop doing:**
- calling `_draw_boxes()` on top of `annotated_bgr`: the boxes are drawn already
- `merge_final()`: use `result["final"]` and the new top-level keys
- drawing the final verdict frame yourself: use `final_annotated_bgr`

**`SequenceEngine.run_video()`** keeps working unchanged: `on_frame` and `on_step` still work. If you want, switch to
`stream=True`:

```python
for d in infer.run(model_dir, video_path, stream=True, draw=True, stop_event=stop):
    if d["type"] == "frame":
        send_frame(d["annotated_bgr"])                 # boxes + HUD, full size
        send_status(d["status_bar"], d["sequence"], d["events"])
    elif d["type"] == "result":
        send_frame(d["final_annotated_bgr"])           # the verdict card
        send_result(d["verdict"], d["steps"], d["anomalies"], d["final"])
    elif d["type"] == "done":
        summary = d                                    # status, exit_code, result_json, results
```

Without `draw=True`, use `d["image_bgr"]` with `box_original` to draw your own boxes.

**Speed:** `draw=True` adds the drawing time to every frame. Turn it off if you draw yourself.
