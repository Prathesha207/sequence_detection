"""setup_detection.py - installs OBJECT DETECTION for sop_sequence, ONCE per machine (2 Dec 2026).

    sop-seq-setup-detection C:\\apps\\sop_detection                 (installed with the wheel)
    python -m sop_sequence.setup_detection C:\\apps\\sop_detection   (the same)
      [--merge-into app\\ml\\config\\config.json]   also write the "detection" block into your own config.json
      [--conda <conda.exe>]   [--dry-run]   (only print what it would do)

Detect objects (detect_objects) and the detector training of Train (step P) run in TWO environments of their own,
started by the package as separate processes - WeVisOne-VL needs transformers 5.12, the detection code 4.57, and the
application environment has its own packages. This makes them, in <target>:
  env_detection\      the detection environment: SAM2, DINOv2, YOLO, WeDetect, dataset + detector training
  env_wevisone\       the WeVisOne-VL environment (the primary detector)
  WeDetect\           the fallback detector's code + checkpoints\wedetect_large.pth + xlm-roberta-large\ (tokenizer)
  checkpoints\        sam2.1_hiera_large.pt
  detection_code\     the detection code the package runs (shipped in the wheel)
  config.json         every path above -> pass it as config= to check_setup / detect_objects / train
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
WEVISONE_GIT = "git+https://github.com/Tencent/WeVisOne-VL.git"
WEDETECT_GIT = "https://github.com/WeChatCV/WeDetect"
SAM2_CKPT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"
CODE = ["detection_train.py", "describe_detect.py", "prompt_to_detector.py", "det_workers/wevisone_worker.py"]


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
        self.n, self.total, self.T0 = 0, 7, time.time()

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
        dpy, wpy = env_python(t / "env_detection"), env_python(t / "env_wevisone")

        self.step("the detection environment (environment_detection.yml: CUDA torch, YOLO, DINOv2, transformers 4.57)")
        if self.ok(dpy, "import torch, ultralytics, timm"):
            self.skip(str(dpy))
        else:
            self.env(t / "env_detection", yml / "environment_detection.yml")

        self.step("SAM2 - segmentation + tracking (from its official source, after torch)")
        if self.ok(dpy, "import sam2"):
            self.skip("sam2 importable")
        else:                                          # its optional CUDA extension is not needed
            self.run([dpy, "-m", "pip", "install", "--no-build-isolation", SAM2_GIT], env={"SAM2_BUILD_CUDA": "0"})

        self.step("the WeVisOne-VL environment (environment_wevisone.yml: CUDA torch, transformers 5.12)")
        if self.ok(wpy, "import torch, transformers, qwen_vl_utils"):
            self.skip(str(wpy))
        else:
            self.env(t / "env_wevisone", yml / "environment_wevisone.yml")

        self.step("the WeVisOne-VL code (--no-deps: its own pins incl. matplotlib==3.11.0 fail on Windows)")
        if self.ok(wpy, "import wevisone_vl"):
            self.skip("wevisone_vl importable")
        else:
            self.run([wpy, "-m", "pip", "install", "--no-deps", WEVISONE_GIT])

        self.step("WeDetect - the fallback detector: its code, wedetect_large.pth (3.2 GB), the xlm-roberta tokenizer")
        wd = t / "WeDetect"
        if (wd / "deploy").is_dir():
            self.skip("code there")
        else:
            self.run(["git", "clone", WEDETECT_GIT, wd])
        if (wd / "checkpoints" / "wedetect_large.pth").is_file() and (wd / "xlm-roberta-large" / "tokenizer.json").is_file():
            self.skip("model files there")
        else:
            self.run([dpy, "-c", "import sys; from huggingface_hub import hf_hub_download, snapshot_download; "
                      "r = sys.argv[1]; hf_hub_download('fushh7/WeDetect', 'wedetect_large.pth', local_dir=r + '/checkpoints'); "
                      "snapshot_download('FacebookAI/xlm-roberta-large', local_dir=r + '/xlm-roberta-large', allow_patterns="
                      "['config.json', 'tokenizer.json', 'tokenizer_config.json', 'sentencepiece.bpe.model'])", wd])

        self.step("the SAM2.1 large checkpoint (sam2.1_hiera_large.pt, ~0.9 GB)")
        ck = t / "checkpoints" / "sam2.1_hiera_large.pt"
        if ck.is_file() and ck.stat().st_size > 500e6:
            self.skip(str(ck))
        else:
            if not self.dry:
                ck.parent.mkdir(parents=True, exist_ok=True)
            self.run([dpy, "-c", "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])",
                      SAM2_CKPT_URL, ck])

        self.step("the detection code + config.json")
        dc = t / "detection_code"
        print(f"    copy {code} -> {dc}", flush=True)
        if not self.dry:
            for f in CODE:
                (dc / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(code / f, dc / f)
        det = {"python": dpy.as_posix(), "root": dc.as_posix(), "wevisone_python": wpy.as_posix(),
               "wedetect_root": wd.as_posix(), "sam2_checkpoint": ck.as_posix()}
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
            for name, py, mods in (("detection env", dpy, "torch, transformers, sam2, ultralytics"),
                                   ("wevisone env ", wpy, "torch, transformers, wevisone_vl")):
                subprocess.run([str(py), "-c", f"import {mods}; import torch, transformers; print('    {name}: torch', "
                                f"torch.__version__, '| CUDA', torch.cuda.is_available(), '| transformers', "
                                f"transformers.__version__)"])
        mins = (time.time() - self.T0) / 60
        print(f"\nDone ({mins:.0f} min). Your config file: {cfg}\n"
              f"  in the application:  train.check_setup(config=r\"{merge_into or cfg}\")\n"
              f"  The first Detect also downloads DINOv2, the YOLO base weights and WeVisOne-VL-2B (~4.6 GB) by "
              f"itself (internet needed once).", flush=True)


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
