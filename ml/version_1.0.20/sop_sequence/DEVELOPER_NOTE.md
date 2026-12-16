# Developer note: detect objects → train → inference

The application has three buttons. Each button calls **one function**. Everything else happens inside that
function.

| Button in the application | Call | File |
|---|---|---|
| **Detect objects from prompt** | `train.detect_objects(video, prompt)` | `train.py` |
| **Train** | `train.train(session=...)` | `train.py` |
| **Run / Inspect** | `infer.main(model_dir, input)` (frame list), `infer.run(model_dir, input)` or `infer.open_session(model_dir)` | `infer.py` |

The `session` folder returned by **Detect** is passed to **Train**. The model folder made by **Train** is
passed to **inference**. One session = one video + one SOP + its detector + its sequence model.

```python
import threading, train, infer

stop = threading.Event()                                    # the Stop button calls stop.set()

r = train.detect_objects("good.mp4", prompt=sop_text, on_progress=show, stop_event=stop)
if r["status"] in ("ok", "warning"):                        # enable the Train button
    res = train.train(session=r["session"], on_progress=show, stop_event=stop)
    if res["status"] == "ok":
        out = infer.run(res["output_dir"], "test.mp4")      # = <session>/sequence_model
        print(out["results"][0]["verdict"])                 # NORMAL / ANOMALY / UNCERTAIN
```

Rules for the application:

- None of these three calls raises. Check `status` and show `message` (Detect) or `error` (Train) to the user.
- `detect_objects()` and `train()` block until they finish. Run them in a worker thread and keep the `stop_event`.
- The GPU runs one thing at a time. Do not start Detect and Train together.

**New in 1.0.11 (3 Dec).** No function or argument changed; the frame dicts only gained keys. Replace the
`detection_code` folder your config's `detection.root` points to with the new `dist/detection_code`.

- **Boxes in your frame's pixels:** every detection in a frame dict now also has `"box_original"`, the same box in
  the original frame's pixels (`"source_size"`), so you can draw it straight on your frame. `"box"` is still there,
  in the scaled-down analysed frame (`"frame_size"`, at most 1280 px).
- **"Not done properly" check in inference:** for example, a box closed with a flap left out. Each step that changes
  an object's look (open / close) is compared patch by patch with the good video; the box at the end of the video is
  judged on this alone. The step then shows as `MISSING` with "NOT DONE PROPERLY" and the verdict is `ANOMALY`.
  `train()` learns what it needs (D3 / D4); nothing to call.
- Fewer wrong boxes (overkills): a box on something that lay unchanged in the background since the first frame is
  dropped, and an object the SOP puts *into / onto* something must lie inside it on the last frame.
- A tracked object whose mask grows or shrinks far from its usual size is dropped, so it does not spread onto the
  hand or the box.
- Open / closed states follow the SOP order (for example "take the closed box and open it").
- About 25–80 s faster: WeVisOne-VL is loaded once per Detect, not twice. Its worker runs without a console window.

**New in 1.0.12 (3 Dec).** No function, argument or result key changed. Models trained before this still work;
retrain to get the identity references and the shape check. Replace the `detection_code` folder with the new
`dist/detection_code`. Install into the one environment (`sop_one`) with `install_sop_sequence.bat
<sop_one python.exe>`: it sees the environment and installs only the wheel (`--no-deps`), so the tested versions
stay as they are.

- **Same engine as the main application.** `inference/infer.py` and `training/sop_engine.py` are now generated from
  the application's `sopmon/` code (`tools/sync_inference_engine.py`, `tools/build_training_engine.py`). For the
  same model and video, the package and the application give the same verdict, steps and reasons.
- **Object identity:** each physical object is followed as one track. A look-alike that never takes part (for
  example a "mouse" detected at the edge of the image that never moves and is never touched) is ignored. Its
  appearance is compared with the good video's objects (DINOv2). `train()` saves these references as
  `trained/<model>/identity_bank.npz`. An object that a hand moves is never dropped because of how it looks.
- **Placement:** an object cannot jump across the image in under half a second. An object that went inside its
  destination stays inside for 1 s while hidden. A destination that changes state (open box → closed box) stays
  the same object.
- **Still in its earlier state at the end = not done:** for example, "close the box" never seen and the box still
  "open box" in the last 2 s. The step is `MISSING` ("not done: at the end its box is still 'open box'") and the
  verdict is `ANOMALY`, not `UNCERTAIN`.
- **Shape check:** the closed box's outline (SAM2) is compared with the good video's. The frames are read from the
  video at even times, so a slow live run does not miss them.
- **SAM2 weights (not shipped in the wheel, since 1.0.19):** the shape check and the identity references need the **SAM2.1 Large** file (the original
  `sam2.1_hiera_large.pt`, about 0.9 GB; the file name must contain `sam2.1`). Set its path in `training/config.json` →
  `"sam2_weights": "weights/sam2.1_hiera_large.pt"` (absolute, or relative to the package folder; your own config
  file given by `SOP_SEQUENCE_CONFIG` overrides it). Search order: `SOP_SAM2_WEIGHTS`, the config path,
  `weights/sam2.1_hiera_large.pt`, `weights/sam2.1_l.pt`. If none is found, `sam2.1_l.pt` is downloaded once into
  `weights/`. Without a network, these two checks are skipped and everything else works. Set `SOP_SAM2_DOWNLOAD=0`
  to stop the download. The file must be SAM2.1 Large; a name without `sam2.1` is refused with a message.
- **Detection (Detect):** a part the SOP puts into something that is closed at the end ("battery into the mouse,
  mouse into the box, close the box") gets no last-frame reference. On the last frame it cannot be seen, and its
  name was being put on whatever looked closest, such as the picture printed on the box lid.

**Changes after 1.0.12 (6 Dec): code restructured, no result changed.** `infer.py`, `train.py` and
`training/train_sequence.py` are laid out in sections (Configuration, loading, inputs, session, results, the one
call, CLI), with one-line comments. For the same model and video the verdicts, steps and detections are the same.

- **`infer.main(model_dir, inputs)` returns the frame-by-frame results:** a list with one dict per frame, in order
  (the same keys as a `run(stream=True)` frame, without the images). The verdicts are in `result.json`
  (`output_dir`). Optional: `model`, `name`, `fps`, `output_dir`, `stop_event`, `on_frame`, `on_step`.
- `main()` also takes the command-line arguments and returns the same frame list:
  `infer.main(["--model_dir", pkg, "--input", "test.mp4", "--name", "cycle_1"])`.
- **There is no command line for inference.** Read the frames yourself and call `infer.main(frames, model_dir)` (see `example_infer_video.py`).
- **`train.train()` returns the time estimate and the stages:**
  - `estimate`: `{"detector_s", "sequence_s", "total_s", "frames", "steps": {"P", "D", "D3"}}`.
  - `stages`: every step A–E with `status` (`done` / `failed` / `stopped` / `not run` / `skipped`), `seconds` and
    `estimated_s`. Step D also lists its stages 0–8 the same way.
  - Both are written to `result.json` too.
  - The first progress event is now `kind: "estimate"` for every training, not only with a session.

**Changes after 1.0.12 (8 Dec): object detection v4.** The function names and arguments are unchanged.

- **New stage in Detect objects:** `stage_key: "identity"` ("Deciding which object is which") runs after
  `objects`. Show it like the other stages. It adds a few minutes (about 5 for a box task, 8 for 9 mouse parts).
  Turn it off with `"identity": false` in `"detection"` of your config.json.
- **Tiny parts (under 40 px, such as a screw) are checked automatically:** boxes on screw holes and similar places
  are removed. This assumes one physical part of each kind.
- **Open / closed states are kept,** and a warning is given when an object named in the SOP gets no label.
- **Install:** run `sop-seq-setup-detection` again so the new detection files are copied. The first Detect downloads
  SigLIP2 and DINOv3 (internet needed once). DINOv3 has Meta's own licence: check it before commercial use.
- **Not changed:** the sequence training and inference. The sequence SOP must use the same object names as
  detection (e.g. "top shell", not "top cover").

---

## 9 Dec additions

- **`sop_numbered`**: `detect_objects()` and `train()` return the SOP as numbered steps. A prompt that is already numbered is kept; free text is rewritten by Qwen using only the user's own words (checked against the detected objects, rule-based split if Qwen's answer fails the check). Training uses these steps.
- **Session folder as model**: `infer.main` and `infer.load_model` accept the session folder (`<session>/sequence_model` is found automatically).
- **Load once**: `SOPInspector(model_dir_or_session)` - `load_model()` once, then `reset(fps)`, `process_frame(frame)`, `draw(frame)`, `result()`, `process_video(path, out_path)`, `unload_model()`; each frame dict also has `frame_index`, `fps`, `latency_ms`.
- **GPU**: during detection Qwen waits in CPU RAM (about 2 s) while SAM 3 / SAM 2 use the GPU, instead of a 25 s reload (needs about 9 GB free RAM, else it is reloaded as before).
- **Models shipped**: detectors `mouse_sam3whole`, `box_sam3follow` (registered, disabled) and the sequence model `Assembling_box_top_angle_mouse_packing_n_09Dec_1405`. SAM 3 / Qwen / Grounding DINO weights come from `download_models.py` (Hugging Face).

## 1. `train.detect_objects()`: the "Detect objects from prompt" button

```python
train.detect_objects(input, prompt=None, prompt_file=None, session=None, sessions_root=None,
                     on_progress=None, stop_event=None, **detect_settings) -> dict
```

| Argument | What to pass |
|---|---|
| `input` | the GOOD video: the SOP done once, correctly, every step in order |
| `prompt` / `prompt_file` | the SOP as numbered steps, as text or as a file |
| `session` | leave empty to create a new session (`sessions/session_YYYYmmdd_HHMMSS`); pass a folder to run again in it |
| `sessions_root` | where new sessions go (default `sequence_training_inference/sessions/`) |
| `on_progress(ev)` | called for every step (see **Progress events** below) |
| `stop_event` | a `threading.Event`: `set()` stops it |
| `detect_settings` | optional: `fps=5`, `every=10` (defaults in `training/config.json → "detection"`) |

**What it calls, in order** (you do not call these yourself):

```
train.detect_objects
 └─ training/detection_bridge.detect_objects
     ├─ new_session()                   -> sessions/session_<time>/  + session.json
     └─ _run("dataset")                 -> runs ../detection_train.py in the DETECTION Python (config.json)
         └─ detection_train.detect_objects  (= build_dataset)   the 7 steps, stage_key in brackets:
             1 (objects)       prompt_to_detector.objects_from_prompt   objects + open/closed state pairs
             2 (descriptions)  describe_detect.stage_describe           first / last frame: WeVisOne (+ WeDetect fallback) + SAM2
             3 (detection)     describe_detect.stage_keyframes          key frames: detector + SAM2 + DINOv2 look check
             4 (tracking)      prompt_to_detector.stage_track           SAM2 multi-object tracking (automatic)
             5 (verification)  (inside detection_train)                 counts rejected / dropped / incomplete
             6 (repair)        prompt_to_detector.yolo_repair           preliminary YOLOv8s repairs the labels
             7 (dataset)       prompt_to_detector.to_yolo               train / val / test by time + dataset.yaml + checks
```

**Returns** a dict:

| Key | Value |
|---|---|
| `status` | `"ok"`, `"warning"` (usable, see `warnings`), `"failed"` or `"stopped"` |
| `message` | what to show the user: the result, or what went wrong and what to do |
| `session` | the session folder. **Keep it: Train needs it.** |
| `objects` | the object (class) names, e.g. `["open_box", "mouse", "instruction_card", "pen_marker", "close_box"]` |
| `images` | `{"train": 107, "val": 28, "test": 9}` |
| `boxes` | boxes per object per split |
| `warnings` | e.g. `["close_box: only 3 training boxes (needs 5)"]` |
| `dataset` | `<session>/detection/dataset/dataset.yaml` |
| `seconds` | how long it took |
| `failed_stage`, `detail` | only when it failed: the step's `stage_key` and the raw error (for the log) |

Enable the **Train** button only when `status` is `"ok"` or `"warning"`.

---

## 2. `train.train(session=...)`: the "Train" button

```python
train.train(session=None, input=None, output_dir=None, weights=None, prompt=None, prompt_file=None,
            on_progress=None, on_sop=None, on_log=None, stop_event=None, events_jsonl=None,
            detector_model=None, detector_epochs=None, detector_imgsz=None, name=None, kind=None, fps=None,
            python=None, stop_grace_s=60.0) -> dict
```

| Argument | What to pass |
|---|---|
| `session` | **the session from `detect_objects()`**. The video, the SOP and `output_dir` (`<session>/sequence_model`) come from it. |
| `on_progress(ev)` | every step of the detector training and of the sequence training |
| `on_sop(sop)` | called once, as soon as the SOP steps are read: `{"steps": [{"id", "label", "object"}], ...}`. Show the steps list early. |
| `stop_event` | `set()` stops it cleanly (`status: "stopped"`) |
| `detector_model` | optional: `"yolov8s"` (default), `"yolov8s-p2"` (tiny parts) or `"yolo11s"` |
| `detector_epochs`, `detector_imgsz` | optional (defaults 100 and 960, in `config.json`) |
| `weights` | only without a session: an existing detector `.pt`. Then step P is skipped (the old way). |

**What it calls, in order** (in its own process):

```
train.train -> train.main()
  A  step_a_sop               the SOP -> sop_prompt.txt
  P  step_p_detector          THE DETECTION MODEL (only with session and no weights)
       ├─ detection_bridge.check_session      session has a dataset, same video + SOP
       ├─ engine rule_spec                    every SOP step names one of the detected objects
       ├─ detection_bridge.estimate           -> event kind "estimate" (detector_s, sequence_s, total_s)
       └─ detection_bridge.train_detector     -> ../detection_train.py train (= train_model):
              load -> augment -> train (YOLOv8s, early stop) -> pick (balanced epoch) -> save (+ test-split score)
              -> <session>/detector/<session>_detector.pt   (reused if already trained with the same settings)
  B  step_b_detectors         that .pt copied INTO the model package + models.json
  C  step_c_shared            DINOv2 + hand models copied in
  D  step_d_train             the sequence model: training/train_sequence.py stages 0-8
  D2 step_d2_finish           each step's finished look
  D3 step_d3_finish_classifier  "left half-done" classifiers
  E  step_e_clean             work caches removed
```

**Returns** a dict (also written to `<session>/sequence_model/result.json`):

| Key | Value |
|---|---|
| `status` | `"ok"`, `"failed"` or `"stopped"` |
| `error` | what went wrong, for the user (when not ok) |
| `failed_step` | `"P detector"`, `"B detectors"`, `"D train"`, … |
| `output_dir` | the model package. **Pass it to inference.** |
| `session`, `detector` | the session and its detector `.pt` |
| `model_name`, `model_folder` | the sequence model's name and folder |
| `steps`, `sop_steps` | the trained steps |
| `self_check` | the good video checked by the new model (should be NORMAL) |
| `step_times_status` | always `"UNCERTAIN"` (8 Dec): `self_check` repeats the model's own labels, so the step times are not verified. Show them for the user to compare with the video |
| `elapsed_seconds`, `stage_seconds` | the times |
| `estimate` | the expected seconds: `detector_s`, `sequence_s`, `total_s`, `frames`, per step `steps` |
| `stages` | every step A–E: `status`, `seconds`, `estimated_s` (step D: + its stages 0–8) |
| `inference` | the command line to run it |
| `exit_code` | 0 ok, 2 failed, 130 stopped, 1 unexpected error |

---

## 3. Inference: `infer.py` (unchanged)

`model_dir` is `res["output_dir"]`, i.e. `<session>/sequence_model`. That package contains the session's
detector, so inference uses the same detector the sequence model was trained with.

### Video file, camera or stream

```python
infer.run(model_dir, inputs, stream=False, draw=False, on_frame=None, on_step=None, stop_event=None,
          name=None, fps=None, model=None, output_dir=None)
```

| Argument | Needed? | What it is |
|---|---|---|
| `model_dir` | yes | the package from training (`res["output_dir"]`) |
| `inputs` | yes | `"test.mp4"`, a list of files, `"0"` (camera), `"rtsp://..."`, or your own BGR frames / `(frame, t)` pairs |
| `stream` | usually | `True` = a generator, one dict per frame as it is processed |
| `draw` | optional | `True` = each frame has `"annotated_bgr"` (boxes + status bar + sequence panel, full size); each result has `"final_annotated_bgr"` (the FINAL verdict card) |
| `on_frame`, `on_step` | optional | callbacks with each frame dict / step event (same dicts as the stream) |
| `stop_event` | optional | a `threading.Event`; set it to stop (the current input still gets its verdict) |
| `name` | optional | the inspection name (default: the file name) |
| `fps` | optional | only for YOUR frames taken from a video file |
| `model` | optional | a model inside the package (default: the active one) |
| `output_dir` | optional | where `result.json` goes (default `<model_dir>/inference_results`) |

Removed: `show`, `save_video`, `with_image`, `keep_frames`, `keep_loaded` (passing them prints a note; ignored).
The model always stays loaded between calls (`infer.release()` frees it). Every frame dict has `"image_bgr"`, the
original frame (`box_original` is in its pixels). Each result also has `"final"` = the last frame's live state
(`state`, `status`, `status_color`, `steps_done`, `steps_total`, `order_done`, `sequence`, `doing`, `taken`,
`taken_back`, `pending`, `warnings`, `detections`, `t`), and `state` / `status_color` / `order_done` / `steps_done` /
`steps_total` at its top level, so no merging is needed. `infer.draw_boxes(frame, detections)` draws boxes only.
- Returns `{"status", "error", "exit_code", "results": [...]}`. Each entry of `results` has:
  - `"verdict"`: `NORMAL` / `ANOMALY` / `UNCERTAIN`
  - `"sequence"`, `"steps"`: each step is `OK` / `MISSING` / `OUT OF ORDER` / … with its times
  - `"anomalies"`, `"status_bar"`, `"events"`, `"frames"`, `"detections"` (the last frame's boxes)
- With `stream=True` it returns a generator: one dict per frame (`"status_bar"`, `"sequence"`, `"detections"`,
  `"events"`), then the verdict.

### The application's own camera frames

```python
s = infer.open_session(model_dir)      # load once, keep it for the life of the service
s.start("cycle_1")                     # a new inspection
d = s.process_frame(frame_bgr, t)      # every frame -> {"status", "steps_done", "sequence", "detections", "events", ...}
row = s.stop()                         # end of the inspection -> {"verdict", "sequence", "steps", "anomalies", "frames"}
s.close()
```

Drawing the boxes on your own frame (1.0.11):

```python
for det in d["detections"]:            # {"name", "conf", "box", "box_original", "model"}
    x1, y1, x2, y2 = map(int, det["box_original"])   # pixels of frame_bgr (d["source_size"] = [w, h])
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame_bgr, f'{det["name"]} {det["conf"]:.2f}', (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
```

The same keys come in `run(..., stream=True)` frames.

`infer.release(model_dir)` frees the GPU.

---

## Progress events (`on_progress`)

Detect, Train and the sequence training send the same kind of dict:

```python
{"kind": "estimate" | "stage_started" | "stage_done" | "stage_warning" | "stage_failed",
 "phase": "detect" | "detector" | (sequence: no phase, "stage" 0-8),
 "stage": "P1" | "P2" | 0..8,  "stage_key": "tracking",
 "stage_name": "Tracking the objects through the video (SAM2)",   # show this
 "message": "...",  "seconds": 164,                               # the step's time, when done
 "eta_s": 111, "overall_pct": 74.3, "stage_eta_s": 110}           # time left, % done
```

- The first event of Detect and of Train is `kind: "estimate"`, with the expected time per step and `total_s`.
  Show it before anything finishes.
- The Detect steps (`stage_key`, in order): `objects`, `descriptions`, `detection`, `tracking`, `verification`,
  `repair`, `dataset`.
- The detector training steps (`phase: "detector"`): `load`, `augment`, `train`, `pick`, `save`.
- After those come the existing sequence events (stage 0–8, `sop_ready`, `finished`), then `kind: "result"`.

---

## Messages when something goes wrong

All messages come from `training/detection_bridge.explain()`.

| Situation | Message (start) |
|---|---|
| video missing or unreadable | "The video cannot be read. Check that the file exists…" |
| SOP has no numbered steps / objects | "No objects were found in the SOP. Write it as numbered steps…" |
| GPU out of memory | "The graphics card ran out of memory during '<step>'. Close other programs using the GPU…" |
| no NVIDIA GPU | "No usable NVIDIA graphics card was found…" |
| disk full | "The disk is full. Free some space (each session needs about 1-3 GB)." |
| same session already running | "This session is already running in another window or process…" |
| model download failed | "A model file could not be loaded or downloaded during '<step>'…" |
| an object found too rarely | "Some objects were not found often enough to learn them: <which>…" |
| Train before Detect / no session | "There is no dataset for this session yet. Click 'Detect objects' first…" |
| video or SOP changed after Detect | "The video or the SOP changed after 'Detect objects'. Run it again…" |
| an SOP step names no detected object | "A step of the SOP names no object the detection model knows: …" |
| detector too weak (test mAP50 < 0.5) | "The detection model is not accurate enough (test mAP50 0.32 < 0.50)…" |
| detection not installed here | "Object detection is not installed on this computer: its Python (…) was not found…" |
| stopped | "Stopped by the user during '<step>'. Finished steps are kept and reused next time." |
| anything else | "Something went wrong during '<step>': <the error>" |

---

## The session folder

```
sessions/session_20261201_205459/
  session.json      video, prompt, created; detect_status / _message; detector_status, detector, detector_test;
                    sequence_status, sequence_model   <- read it to show a session's state
  sop_prompt.txt
  detection/        dataset/ (images + labels: train/val/test, dataset.yaml), key frames, labels, checks, pipeline.json
  detector/         <session>_detector.pt + its training chart / scores
  sequence_model/   the package for infer.py (holds a copy of the detector)
  logs/             detect_events.jsonl, train_events.jsonl, sequence_events.jsonl
```

Helpers in `training/detection_bridge.py`:

| Function | Returns |
|---|---|
| `latest_session()` | the newest session folder (or None) |
| `session_info(session)` | its `session.json` |
| `check_setup()` | `{"ok", "message"}`: is object detection installed here? Call it at application start. |
| `estimate(session)` | `{"detector_s", "sequence_s", "total_s"}`: Train's time, before it starts |

---

## Setup (once per machine)

Install the environment and the package as in `INSTALL_ONE_ENV.md`. SAM 3 needs `hf auth login` once.
WeVisOne-VL and WeDetect are no longer used: nothing to install for them.

## Your config.json

The wheel has no config file inside: keep `config.json` in your own project. Set `sam2_folder` to the folder for the
SAM 2 files (they are downloaded into it the first time), and give the config's path to the calls:

```python
import sop_sequence
CONFIG = "D:/app/config.json"                       # any folder

print(sop_sequence.check_setup(config=CONFIG))      # {"ok": True, "message": "object detection ready", ...}
sop_sequence.detect_objects("good.mp4", prompt=sop, config=CONFIG)
sop_sequence.train(input="good.mp4", prompt=sop, model_dir="D:/models/box", config=CONFIG)
```

Instead of `config=`, the environment variable `SOP_SEQUENCE_CONFIG` can hold the path. Inference needs no config.

Settings you leave out keep their defaults. A missing or broken file is an error with its name. Delete old keys
`wevisone_python` and `wedetect_root`; `"primary"` must be `"sam3_follow"` and `"fallback"` `""`.

## Command line (if the application starts it as a process)

```
python train.py --detect_only --input good.mp4 --prompt "1. ..."     # prints [RESULT] {"session": ..., ...}
python train.py --session <session> --events_jsonl ev.jsonl --stop_file <session>/STOP
python example_infer_video.py <session> test.mp4
```
