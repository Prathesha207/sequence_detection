"""setup_detection.py - installs OBJECT DETECTION for sop_sequence, ONCE per machine (2 Dec 2026).

    sop-seq-setup-detection C:\\apps\\sop_detection                 (installed with the wheel)
    python -m sop_sequence.setup_detection C:\\apps\\sop_detection   (the same)
      [--merge-into app\\ml\\config\\config.json]   also write the "detection" block into your own config.json
      [--conda <conda.exe>]   [--dry-run]   (only print what it would do)

Detect objects (detect_objects) and the detector training of Train (step P) run in ONE environment of their own
(environment_one.yml, transformers 5.12), started by the package as a separate process. This makes, in <target>:
  env_detection\      the detection environment: SAM 3, Qwen3-VL, SAM 2, DINOv2, YOLO training
  detection_code\     the detection code the package runs (shipped in the wheel)
  config.json         the two paths above -> pass it as config= to check_setup / detect_objects / train
The model files are downloaded by themselves the first time.
Every step is skipped when it is already done: after a failure, run it again and it goes on where it stopped.
Needs: conda (Miniconda / Anaconda), git, internet, an NVIDIA GPU with 8 GB or more, ~25 GB of free disk.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAM2_GIT = "git+https://github.com/facebookresearch/sam2.git"
OPENCV_PIN = "opencv-python==4.13.0.92"
# the detection code the package runs (v4, 8 Dec); build_wheel.py ships exactly this list
CODE = ["detection_train.py", "describe_detect.py", "prompt_to_detector.py",
        "ref_identity.py", "tiny_verify.py", "timeline.py", "det_sam31.py", "sopmon/__init__.py", "sopmon/mp_hands.py",
        "weights/hand_landmarker.task",
        "sam3_dataset.py", "sam3_follow.py", "sam3_tiny.py", "sam3_words.py", "sam3_identity.py",   # (9 Dec) SAM 3
        "sam3_test_gui.py", "box_propagate.py", "sop_numbering.py"]


def files_dir(kind):
    """the shipped files: in the installed package sop_sequence/detection_setup/ (the .yml) and detection_code/;
    in the source folder the .yml next to this file and the code in the folder above"""
    if kind == "yml":
        return HERE / "detection_setup" if (HERE / "detection_setup").is_dir() else HERE
    return HERE / "detection_code" if (HERE / "detection_code").is_dir() else HERE.parent


def env_python(env):
    return env / ("python.exe" if os.name == "nt" else "bin/python")


class Setup:
    def __init__(self, target, conda, dry):
        self.t, self.conda, self.dry = Path(target).resolve(), conda, dry
        self.n, self.total, self.T0 = 0, 4, time.time()

    def step(self, title):
        self.n += 1
        print(f"\n[{self.n}/{self.total}] {title}", flush=True)

    def run(self, cmd, env=None):
        print("    $ " + " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd), flush=True)
        if self.dry:
            return
        r = subprocess.run([str(c) for c in cmd], env=dict(os.environ, **(env or {})))
        if r.returncode != 0:
            raise SystemExit(f"\nSETUP FAILED in step {self.n} (exit code {r.returncode}) - see the message above. "
                             f"Fix it and run the same command again: finished steps are skipped.")

    def env(self, prefix, yml_file):
        """create the environment - or, when its folder is left from a stopped run, bring it up to date"""
        how = "update" if (prefix / "conda-meta").is_dir() else "create"
        self.run([self.conda, "env", how, "-p", prefix, "-f", yml_file])

    def ok(self, py, code):
        """does `code` run in that python? (a finished step is skipped)"""
        if self.dry or not py.is_file():
            return False
        return subprocess.run([str(py), "-c", code], capture_output=True).returncode == 0

    def skip(self, why):
        print(f"    already done ({why}) - skipped", flush=True)

    def main(self, merge_into=None):
        t = self.t
        print(f"[setup] object detection for sop_sequence -> {t}" + ("   (DRY RUN: nothing is changed)" if self.dry
                                                                     else ""), flush=True)
        if not self.dry:
            t.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(t).free / 2 ** 30
            if free < 25:
                print(f"    WARNING: only {free:.0f} GB free on that disk (about 25 GB needed)", flush=True)
        yml, code = files_dir("yml"), files_dir("code")
        dpy = env_python(t / "env_detection")                  # the ONE environment

        self.step("the detection environment (environment_one.yml: CUDA torch, transformers 5.12, YOLO, mediapipe)")
        if self.ok(dpy, "import torch, ultralytics, timm, transformers, qwen_vl_utils, mediapipe; "
                        "assert transformers.__version__.startswith('5.')"):
            self.skip(str(dpy))
        else:
            self.env(t / "env_detection", yml / "environment_one.yml")

        self.step("SAM2 - segmentation + tracking (from its official source, after torch)")
        if self.ok(dpy, "import sam2"):
            self.skip("sam2 importable")
        else:                                          # its optional CUDA extension is not needed
            self.run([dpy, "-m", "pip", "install", "--no-build-isolation", SAM2_GIT], env={"SAM2_BUILD_CUDA": "0"})

        self.step("OpenCV 4.13 (mediapipe pulls opencv-contrib-python 5.x, which replaces the tested cv2)")
        if self.ok(dpy, "import cv2; assert cv2.__version__.startswith('4.13')"):
            self.skip("cv2 4.13")
        else:
            self.run([dpy, "-m", "pip", "uninstall", "-y", "opencv-contrib-python"])
            self.run([dpy, "-m", "pip", "install", "--force-reinstall", "--no-deps", OPENCV_PIN])

        self.step("the detection code + config.json")
        dc = t / "detection_code"
        print(f"    copy {code} -> {dc}", flush=True)
        if not self.dry:
            for f in CODE:
                (dc / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(code / f, dc / f)
        det = {"python": dpy.as_posix(), "root": dc.as_posix()}
        cfg = t / "config.json"
        print(f"    write {cfg}", flush=True)
        if not self.dry:
            old = json.loads(cfg.read_text(encoding="utf-8-sig")) if cfg.is_file() else {}
            old["detection"] = dict(old.get("detection") or {}, **det)
            cfg.write_text(json.dumps(old, indent=1), encoding="utf-8")
        if merge_into:
            m = Path(merge_into)
            print(f"    merge the \"detection\" paths into {m}", flush=True)
            if not self.dry:
                J = json.loads(m.read_text(encoding="utf-8-sig")) if m.is_file() else {}
                J["detection"] = dict(J.get("detection") or {}, **det)
                m.parent.mkdir(parents=True, exist_ok=True)
                m.write_text(json.dumps(J, indent=1), encoding="utf-8")

        print("\n[check]", flush=True)
        if not self.dry:
            subprocess.run([str(dpy), "-c", "import cv2, torch, transformers, sam2, ultralytics, mediapipe; "
                            "print('    detection env: torch', torch.__version__, '| CUDA', torch.cuda.is_available(), "
                            "'| transformers', transformers.__version__, '| cv2', cv2.__version__)"])
        mins = (time.time() - self.T0) / 60
        print(f"\nDone ({mins:.0f} min). Your config file: {cfg}\n"
              f"  in the application:  train.check_setup(config=r\"{merge_into or cfg}\")\n"
              f"  The first Detect also downloads DINOv2, DINOv3, SigLIP2, the YOLO base weights and the SAM models "
              f"by itself (internet needed once; SAM 3 needs `hf auth login` first).", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", default=str(Path.home() / "sop_detection"),
                    help="the folder for everything (default ~/sop_detection)")
    ap.add_argument("--merge-into", help="also write the detection paths into this config.json (your own)")
    ap.add_argument("--conda", default=os.environ.get("CONDA_EXE") or shutil.which("conda") or "conda",
                    help="conda executable (default: $CONDA_EXE / the one on PATH)")
    ap.add_argument("--dry-run", action="store_true", help="only print what it would do")
    a = ap.parse_args(argv)
    if not a.dry_run:
        for tool, hint in ((a.conda, "install Miniconda, or pass --conda <path to conda.exe>"), ("git", "install Git")):
            if not (Path(tool).is_file() or shutil.which(tool)):
                raise SystemExit(f"{tool} not found - {hint}")
    Setup(a.target, a.conda, a.dry_run).main(a.merge_into)


if __name__ == "__main__":
    main()
