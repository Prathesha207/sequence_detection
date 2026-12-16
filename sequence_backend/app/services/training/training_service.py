"""
training_service.py - Lean SOP sequence training orchestrator for sop_sequence 1.0.15.

Delegates ML execution to `app.ml.sequence_training` and maintains live UI job state,
ROI validation, SQLite history, and workspace model deployment.
"""

import json
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.app_paths import (
    get_camera_inference_base_dir,
    get_inference_base_dir,
    get_offline_inference_base_dir,
    get_recordings_base_dir,
)
from app.core.logger import setup_logger
from app.ml import app_state
from app.ml import sequence_inference as seqinf
from app.ml import sequence_training as seqtrain
from app.services.training import training_store as store
from app.services.training import training_workspace as ws_util

logger = setup_logger("training-service")


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _append_log(job: Dict[str, Any], text: str) -> None:
    logs = job.setdefault("logs", [])
    logs.append(f"[{_ts()}] {text}")
    if len(logs) > 400:
        job["logs"] = logs[-400:]


def _steps_from_ml(raw_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "id": s.get("id", idx + 1),
            "action_query": s.get("label") or f"Step {idx + 1}",
            "part": s.get("object") or "",
        }
        for idx, s in enumerate(raw_steps)
    ]


def _parse_roi(raw_roi: Any) -> Optional[List[int]]:
    """Validate optional [x1, y1, x2, y2] ROI box in video pixels."""
    if raw_roi is None:
        return None
    if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4:
        raise ValueError("ROI must be a 4-element [x1, y1, x2, y2] list")
    vals = [float(v) for v in raw_roi]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("ROI coordinates must be finite numbers")
    x1, x2 = min(vals[0], vals[2]), max(vals[0], vals[2])
    y1, y2 = min(vals[1], vals[3]), max(vals[1], vals[3])
    if x1 < 0 or y1 < 0 or (x2 - x1) < 32 or (y2 - y1) < 32:
        raise ValueError("ROI must be at least 32x32 pixels inside the video")
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def _workspace_home_from_package(model_dir: Path) -> Path:
    if model_dir.parent.name.lower() == "sequence_train":
        return model_dir.parent
    if model_dir.parent.parent.name.lower() == "sequence_train":
        return model_dir.parent.parent
    return Path(seqinf.prepare_environment()["home"])


def _build_stage_list(wheel_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    stages: List[Dict[str, Any]] = []
    p1_map, p2_map = seqtrain.read_bridge_stage_maps()
    next_id = 0

    def _add(ml_stage: Any, phase: str, key: str, title: str, desc: str) -> None:
        nonlocal next_id
        stages.append(
            {
                "id": next_id,
                "ml_stage": ml_stage,
                "phase": phase,
                "key": key,
                "title": title,
                "description": desc,
                "status": "pending",
                "duration_seconds": None,
                "sub_progress": None,
            }
        )
        next_id += 1

    for key, desc in p1_map.items():
        _add("P1", "detect", key, desc, desc)
    for key, desc in p2_map.items():
        _add("P2", "detector", key, desc, desc)
    for idx, key, title, detail in wheel_cfg.get("stages") or []:
        _add(idx, "sequence", key, title, detail)
    return stages


def _resolve_stage_idx(
    stages_arr: List[Dict[str, Any]],
    is_detect: bool,
    is_detector: bool,
    raw_stage: Any,
    stage_key: str,
) -> Optional[int]:
    if is_detect:
        return next((i for i, s in enumerate(stages_arr) if s["phase"] == "detect" and stage_key and s["key"] == stage_key), None)
    if is_detector:
        return next((i for i, s in enumerate(stages_arr) if s["phase"] == "detector" and stage_key and s["key"] == stage_key), None)
    if isinstance(raw_stage, int):
        return next((i for i, s in enumerate(stages_arr) if s["phase"] == "sequence" and s.get("ml_stage") == raw_stage), None)
    return next((i for i, s in enumerate(stages_arr) if stage_key and s["key"] == stage_key), None)


def _apply_ml_event(job: Dict[str, Any], ev: Dict[str, Any], rt: Optional[Dict[str, Any]] = None) -> int:
    """Update job state in-place from a sop_sequence.train on_progress event."""
    kind = ev.get("kind")
    stages_arr = job.get("stages") or []
    phase = str(ev.get("phase") or "")
    raw_stage = ev.get("stage")
    stage_key = str(ev.get("stage_key") or "")
    is_detect = phase == "detect" or raw_stage == "P1"
    is_detector = phase == "detector" or raw_stage == "P2"
    now = time.time()

    prog = ev.get("progress")
    if isinstance(prog, dict):
        if prog.get("progress_percent") is not None and kind != "result":
            ml_pct = float(prog["progress_percent"])
            if rt is not None and ml_pct > rt.get("ml_pct", 0.0):
                rt["ml_pct"] = ml_pct
                rt["ml_pct_ts"] = now
            job["progress_percent"] = max(job.get("progress_percent", 0), min(99, int(round(ml_pct))))
        if prog.get("remaining_s") is not None:
            rem_s = max(0.0, float(prog["remaining_s"]))
            if rt is not None:
                rt["ml_eta_s"] = rem_s
                rt["ml_pct_ts"] = now
            job["eta_seconds"] = int(round(rem_s))
        if prog.get("estimated_total_s") is not None:
            job["estimated_total_seconds"] = max(0, int(round(float(prog["estimated_total_s"]))))
        if prog.get("elapsed_s") is not None:
            job["elapsed_seconds"] = max(int(job.get("elapsed_seconds") or 0), int(round(float(prog["elapsed_s"]))))

    target_idx = _resolve_stage_idx(stages_arr, is_detect, is_detector, raw_stage, stage_key)
    st_num = target_idx if target_idx is not None else int(job.get("current_epoch") or 0)

    if kind == "estimate":
        if ev.get("detector_s") is not None:
            job["estimated_detector_seconds"] = int(round(float(ev["detector_s"])))
        if ev.get("sequence_s") is not None:
            job["estimated_sequence_seconds"] = int(round(float(ev["sequence_s"])))
        phase_filter = "detect" if is_detect else ("detector" if is_detector else None)
        stage_map = ev.get("stages")
        if isinstance(stage_map, dict):
            for s in stages_arr:
                if phase_filter and s["phase"] != phase_filter:
                    continue
                if s["key"] in stage_map and stage_map[s["key"]] is not None:
                    val = round(float(stage_map[s["key"]]), 1)
                    s["estimated_seconds"] = val
                    s.setdefault("stage_eta_seconds", val)
        if ev.get("message"):
            _append_log(job, f"Estimated time: {ev['message']}")

    if ev.get("stage_eta_s") is not None:
        job["stage_eta_seconds"] = int(round(float(ev["stage_eta_s"])))
    if ev.get("stage_name"):
        job["stage_name"] = str(ev["stage_name"])
    elif isinstance(prog, dict) and prog.get("step_name") and not job.get("stage_name"):
        job["stage_name"] = str(prog["step_name"])

    if ev.get("message") or ev.get("stage_detail"):
        job["stage_detail"] = str(ev.get("message") or ev.get("stage_detail"))
    elif isinstance(prog, dict) and prog.get("message"):
        job["stage_detail"] = str(prog["message"])

    if target_idx is not None and ev.get("stage_eta_s") is not None:
        est_val = round(float(ev["stage_eta_s"]), 1)
        stages_arr[target_idx]["stage_eta_seconds"] = est_val
        stages_arr[target_idx].setdefault("estimated_seconds", est_val)

    if kind == "stage_started":
        job["current_epoch"] = st_num
        if rt is not None:
            rt["active_stage_id"] = st_num
            rt["active_stage_ts"] = now
        for s in stages_arr:
            if s["id"] < st_num and s["status"] not in ("done", "warning"):
                s["status"] = "done"
            elif s["id"] == st_num:
                s["status"] = "active"
                s["sub_progress"] = 0
                if ev.get("stage_name"):
                    s["title"] = str(ev["stage_name"])
                if ev.get("stage_detail"):
                    s["description"] = str(ev["stage_detail"])
        job["status"] = "preparing" if is_detect else ("evaluating" if raw_stage == 7 else "training")
        tag = "[Detect]" if is_detect else ("[Detector]" if is_detector else "[Sequence]")
        _append_log(job, f"{tag} {job.get('stage_name') or stage_key}...")
    elif kind == "stage_done":
        for s in stages_arr:
            if s["id"] <= st_num:
                if s["status"] != "warning":
                    s["status"] = "done"
                s["sub_progress"] = 100
                s["stage_eta_seconds"] = 0
                if s["id"] == st_num and ev.get("seconds") is not None:
                    s["duration_seconds"] = round(float(ev["seconds"]), 1)
        job["current_epoch"] = min(len(stages_arr), st_num + 1)
        sec_str = f" ({round(float(ev['seconds']), 1)}s)" if ev.get("seconds") is not None else ""
        detail_str = f" — {ev['message']}" if ev.get("message") else ""
        tag = "[Detect]" if is_detect else ("[Detector]" if is_detector else "[Sequence]")
        _append_log(job, f"{tag} Done: {job.get('stage_name') or stage_key}{sec_str}{detail_str}")
        if ev.get("steps"):
            job["steps"] = _steps_from_ml(ev["steps"])
        if rt is not None and rt.get("active_stage_id") == st_num:
            rt["active_stage_id"] = None
    elif kind == "step_started":
        if ev.get("stage_name"):
            job["stage_name"] = str(ev["stage_name"])
        _append_log(job, f"[Step {ev.get('step', '')}] {ev.get('stage_name') or ev.get('step', '')}...")
    elif kind == "step_done":
        sec_str = f" ({round(float(ev['seconds']), 1)}s)" if ev.get("seconds") is not None else ""
        _append_log(job, f"[Step {ev.get('step', '')}] Done{sec_str}")
    elif kind == "finished":
        job["stage_name"] = "Finalizing Model"
        job["stage_detail"] = "Learning finish classifiers and packaging model..."
        _append_log(job, "Finalizing trained model package...")
    elif kind == "stage_warning":
        msg = str(ev.get("message") or "Stage warning")
        st_obj = next((s for s in stages_arr if s["id"] == st_num), None)
        if st_obj:
            st_obj["status"] = "warning"
        if is_detect and msg not in (job.get("detect_warnings") or []):
            job.setdefault("detect_warnings", []).append(msg)
        _append_log(job, f"WARNING: {msg}")
    elif kind == "stage_failed":
        msg = str(ev.get("message") or "Stage failed")
        st_obj = next((s for s in stages_arr if s["id"] == st_num), None)
        if st_obj:
            st_obj["status"] = "failed"
        job["error"] = msg
        job["stage_detail"] = msg
        _append_log(job, f"ERROR: {msg}")
    elif kind == "sop_ready" and ev.get("steps"):
        job["steps"] = _steps_from_ml(ev["steps"])
        _append_log(job, f"SOP parsed: {len(job['steps'])} step(s)")
    elif kind == "scan":
        pct = ev.get("scan_pct") if ev.get("scan_pct") is not None else ev.get("stage_pct")
        if pct is not None:
            st_obj = next((s for s in stages_arr if s["id"] == st_num), None)
            if st_obj:
                st_obj["sub_progress"] = int(round(float(pct)))
    elif kind == "iter":
        kind_tag = str(ev.get("model") or "")
        if kind_tag.upper() in ("TCN", "LSTR"):
            job["model_kind"] = kind_tag.upper()
        job["train_loss"] = round(float(ev.get("loss") or 0.0), 4)
        if ev.get("stage_pct") is not None:
            st_obj = next((s for s in stages_arr if s["id"] == st_num), None)
            if st_obj:
                st_obj["sub_progress"] = int(round(float(ev["stage_pct"])))

    return st_num


def _sync_stages_from_result(job: Dict[str, Any], result_data: Dict[str, Any]) -> None:
    stages_arr = job.get("stages") or []
    stage_secs = result_data.get("stage_seconds") or {}
    seq_sub = {
        sub["key"]: sub
        for st in (result_data.get("stages") or [])
        if isinstance(st, dict) and st.get("step") == "D" and isinstance(st.get("stages"), list)
        for sub in st["stages"]
        if isinstance(sub, dict) and sub.get("key")
    }
    for s in stages_arr:
        sub = seq_sub.get(s.get("key")) if s.get("phase") == "sequence" else None
        if sub is not None:
            if sub.get("status") in ("done", "warning", "failed"):
                s["status"] = sub["status"]
            if sub.get("seconds") is not None:
                s["duration_seconds"] = round(float(sub["seconds"]), 1)
        elif s["status"] != "warning":
            s["status"] = "done"
        s["sub_progress"] = 100
        s["stage_eta_seconds"] = 0
        if s.get("duration_seconds") is None:
            sec_val = stage_secs.get(f"{s.get('ml_stage', s['id'])} {s['key']}")
            if sec_val is not None:
                s["duration_seconds"] = round(float(sec_val), 1)


class RealTrainingService:
    """Orchestrates sop_sequence 1.0.15 training via app.ml.sequence_training."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._current_job: Optional[Dict[str, Any]] = None
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._job_output_dirs: Dict[str, Path] = {}
        self._job_start_ts: Dict[str, float] = {}
        self._job_runtime: Dict[str, Dict[str, Any]] = {}
        self._detection_setup: Optional[Dict[str, Any]] = None
        store.ensure_tables()

    @staticmethod
    def _tail_train_log(job: Dict[str, Any], rt: Dict[str, Any]) -> None:
        """Stream new ML log lines from <session>/logs/train.log into job['logs']."""
        sess_dir = rt.get("session_dir")
        if not sess_dir:
            return
        log_path = Path(sess_dir) / "logs" / "train.log"
        if not log_path.is_file():
            return
        try:
            with open(log_path, "rb") as f:
                offset = int(rt.get("log_offset") or 0)
                f.seek(0, os.SEEK_END)
                size = f.tell()
                if size <= offset:
                    return
                f.seek(offset)
                chunk = f.read(size - offset).decode("utf-8", errors="replace")
                rt["log_offset"] = size
        except OSError:
            return
        for raw in chunk.splitlines():
            line = raw.strip()
            if not line:
                continue
            if len(line) > 9 and line[2] == ":" and line[5] == ":" and line[8] == " ":
                line = line[9:].strip()
            if line.startswith(("=====", "[progress] ", "[STAGE] ", "[ESTIMATE] ", "[RESULT] ")) or line == "warnings.warn(message)":
                continue
            _append_log(job, line)
            job["stage_detail"] = line

    @staticmethod
    def _refresh_live_runtime(job: Dict[str, Any], rt: Dict[str, Any], now: float) -> None:
        """Advance elapsed, ETA, active stage sub-progress, and overall % cleanly between ML events."""
        stages_arr = job.get("stages") or []
        active_id = rt.get("active_stage_id")
        active_stage = (
            stages_arr[active_id]
            if isinstance(active_id, int) and 0 <= active_id < len(stages_arr) and stages_arr[active_id].get("status") == "active"
            else next((s for s in stages_arr if s.get("status") == "active"), None)
        )
        stage_est = float(active_stage.get("estimated_seconds") or 0.0) if active_stage else 0.0
        stage_elapsed = max(0.0, now - float(rt.get("active_stage_ts") or now))
        extra_pct = 0.0

        if active_stage and stage_est > 0.0:
            frac = min(0.95, stage_elapsed / stage_est)
            active_stage["sub_progress"] = max(int(active_stage.get("sub_progress") or 0), int(round(frac * 100)))
            active_stage["stage_eta_seconds"] = max(0, int(round(stage_est - stage_elapsed)))
            job["stage_eta_seconds"] = active_stage["stage_eta_seconds"]
            total_est = float(job.get("estimated_total_seconds") or 0.0)
            if total_est > 0.0:
                extra_pct = (min(stage_est * 0.95, stage_elapsed) / total_est) * 100.0

        computed = int(round(min(99.0, float(rt.get("ml_pct") or 0.0) + extra_pct)))
        if computed == 0 and int(job.get("elapsed_seconds") or 0) >= 2:
            computed = 1
        job["progress_percent"] = max(int(job.get("progress_percent") or 0), min(99, computed))

        ml_eta = float(rt.get("ml_eta_s") or 0.0)
        if ml_eta > 0.0:
            since_ml = max(0.0, now - float(rt.get("ml_pct_ts") or now))
            job["eta_seconds"] = max(0, int(round(ml_eta - since_ml)))

    def check_detection_setup(self, refresh: bool = False) -> Dict[str, Any]:
        if self._detection_setup is not None and not refresh:
            return dict(self._detection_setup)
        cfg_path = ws_util.resolve_external_config_path()
        try:
            res = seqtrain.check_setup(config=cfg_path)
        except Exception as e:
            res = {"ok": False, "message": f"Failed checking detection setup: {e}"}
        self._detection_setup = res
        return dict(res)

    def get_default_output_dir(self) -> str:
        return str(ws_util.get_packages_dir().parent)

    def get_storage_paths(self) -> Dict[str, str]:
        saved_out = store.get_saved_output_root()
        ws_dir = ws_util.resolve_workspace_dir(saved_out)
        return {
            "training_dir": str(ws_dir),
            "camera_inference_dir": str(get_camera_inference_base_dir(create=False)),
            "offline_inference_dir": str(get_offline_inference_base_dir(create=False)),
            "recordings_dir": str(get_recordings_base_dir(create=False)),
        }

    def get_config(self) -> Dict[str, Any]:
        saved_out = store.get_saved_output_root()
        return {
            "ok": True,
            "saved_output_dir": saved_out,
            "workspace_dir": str(ws_util.resolve_workspace_dir(saved_out)),
            "default_output_dir": self.get_default_output_dir(),
            "save_camera_inference": store.get_bool_pref("save_camera_inference", True),
            "save_offline_inference": store.get_bool_pref("save_offline_inference", True),
            "storage_paths": self.get_storage_paths(),
            "wheel_config": seqtrain.read_wheel_config(),
            "detection_setup": self.check_detection_setup(),
        }

    def set_saved_output_root(
        self,
        raw_root: str,
        save_camera_inference: Optional[bool] = None,
        save_offline_inference: Optional[bool] = None,
    ) -> Dict[str, Any]:
        cleaned = (raw_root or "").strip()
        try:
            ws = ws_util.resolve_workspace_dir(cleaned)
            ws_util.ensure_inference_workspace(ws)
            store.save_output_root(cleaned)
            if save_camera_inference is not None:
                store.save_bool_pref("save_camera_inference", bool(save_camera_inference))
            if save_offline_inference is not None:
                store.save_bool_pref("save_offline_inference", bool(save_offline_inference))
            seqinf.set_data_home(str(ws) if cleaned else None)
            return {
                "ok": True,
                "saved_output_dir": cleaned,
                "workspace_dir": str(ws),
                "inference_dir": str(get_inference_base_dir()),
                "save_camera_inference": store.get_bool_pref("save_camera_inference", True),
                "save_offline_inference": store.get_bool_pref("save_offline_inference", True),
                "storage_paths": self.get_storage_paths(),
            }
        except Exception as e:
            logger.error(f"Failed setting output folder '{raw_root}': {e}")
            return {"ok": False, "error": f"Cannot prepare output folder: {e}"}

    def set_save_preferences(
        self,
        save_camera_inference: Optional[bool] = None,
        save_offline_inference: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if save_camera_inference is not None:
            store.save_bool_pref("save_camera_inference", bool(save_camera_inference))
        if save_offline_inference is not None:
            store.save_bool_pref("save_offline_inference", bool(save_offline_inference))
        return {
            "ok": True,
            "save_camera_inference": store.get_bool_pref("save_camera_inference", True),
            "save_offline_inference": store.get_bool_pref("save_offline_inference", True),
            "storage_paths": self.get_storage_paths(),
        }

    def get_current_job(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self._current_job is not None and (not job_id or self._current_job.get("job_id") == job_id):
                if self._current_job.get("status") in ("preparing", "training", "evaluating"):
                    now = time.time()
                    st_ts = self._job_start_ts.get(self._current_job["job_id"])
                    if st_ts:
                        self._current_job["elapsed_seconds"] = max(
                            self._current_job.get("elapsed_seconds", 0),
                            max(0, int(now - st_ts)),
                        )
                    rt = self._job_runtime.get(self._current_job["job_id"])
                    if rt is not None:
                        self._tail_train_log(self._current_job, rt)
                        if self._stop_event.is_set():
                            self._current_job["stage_detail"] = "Stopping training cleanly..."
                        else:
                            self._refresh_live_runtime(self._current_job, rt, now)
                snap = dict(self._current_job)
                if snap.get("stages"):
                    snap["stages"] = [dict(s) for s in snap["stages"]]
                return snap

        if job_id:
            persisted = store.get_job_by_id(job_id)
            if persisted:
                return persisted

        wheel_cfg = seqtrain.read_wheel_config()
        return {
            "job_id": "",
            "status": "idle",
            "current_epoch": 0,
            "total_epochs": wheel_cfg["total_stages"],
            "progress_percent": 0,
            "train_loss": 0.0,
            "accuracy": None,
            "eta_seconds": 0,
            "elapsed_seconds": 0,
            "logs": ["[System] Training engine idle. Record or upload a demonstration video to start."],
            "steps": [],
            "selected_video": None,
            "model_name": "",
            "model_kind": wheel_cfg["kind"],
            "fps": wheel_cfg["fps"],
            "created_at": datetime.utcnow().isoformat(),
        }

    def reset_current_job(self) -> Dict[str, Any]:
        with self._lock:
            if self._worker_thread and self._worker_thread.is_alive():
                return {"error": "Cannot reset while training is actively running", "busy": True}
            self._current_job = None
        return self.get_current_job()

    def get_history(self) -> List[Dict[str, Any]]:
        return store.get_history(limit=50)

    def _resolve_video_path(self, payload: Dict[str, Any]) -> Optional[str]:
        explicit = (payload.get("video_path") or "").strip()
        if explicit and os.path.isfile(explicit):
            return os.path.abspath(explicit)

        vid_name = (payload.get("dataset_video_name") or "").strip()
        if vid_name:
            try:
                from app.services.inference.video_inference_service import video_inference_service

                for sess in reversed(list(video_inference_service.sessions.values())):
                    if sess.get("original_filename") == vid_name:
                        cand = sess.get("inference_video_path") or sess.get("temp_file")
                        if cand and os.path.isfile(cand):
                            return os.path.abspath(cand)
            except Exception:
                pass
        return None

    def start_training(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._worker_thread and self._worker_thread.is_alive():
                return {"error": "A training job is already running", "busy": True, "job": self._current_job}

            job_id = f"train_{int(time.time())}"
            model_name = ws_util.sanitize_name(payload.get("model_name") or "", f"SOP_Model_{int(time.time())}")
            prompt = (payload.get("prompt") or "").strip()
            video_name = payload.get("dataset_video_name") or ""

            if not prompt:
                return {"error": "Training Prompt is required"}

            video_path = self._resolve_video_path(payload)
            if not video_path:
                return {"error": "Training video file not found on disk. Please upload or record a video first."}

            try:
                roi = _parse_roi(payload.get("roi"))
            except ValueError as e:
                return {"error": str(e)}

            setup = self.check_detection_setup()
            if not setup.get("ok"):
                return {"error": setup.get("message") or "Object detection is not ready on this machine."}

            if not app_state.try_enter_training(job_id):
                return {
                    "error": f"GPU is currently in use by {app_state.get_active_inference_kind() or 'another process'} -- stop inference before starting training",
                    "busy": True,
                }

            custom_out = (payload.get("output_dir") or "").strip()
            saved_out = store.get_saved_output_root()
            if custom_out and custom_out != saved_out:
                save_res = self.set_saved_output_root(custom_out)
                if not save_res.get("ok"):
                    app_state.exit_training()
                    return {"error": save_res.get("error", f"Invalid output directory '{custom_out}'")}

            try:
                workspace_dir = ws_util.resolve_workspace_dir(custom_out or saved_out)
                ws_util.ensure_inference_workspace(workspace_dir)
                session_dir = ws_util.resolve_model_output_dir(workspace_dir, model_name, job_id)
                session_dir.mkdir(parents=True, exist_ok=True)
                model_dir = session_dir / "sequence_model"
            except Exception as e:
                app_state.exit_training()
                return {"error": f"Cannot prepare training folder: {e}"}

            self._job_output_dirs[job_id] = model_dir
            wheel_cfg = seqtrain.read_wheel_config()
            stages_list = _build_stage_list(wheel_cfg)
            est = seqtrain.compute_bridge_estimate(None, video_path, wheel_cfg["fps"])
            est_tot = int(round(float(est["total_s"]))) if est.get("total_s") is not None else None

            self._job_start_ts[job_id] = time.time()
            self._job_runtime[job_id] = {
                "session_dir": session_dir,
                "log_offset": 0,
                "ml_pct": 0.0,
                "ml_pct_ts": self._job_start_ts[job_id],
                "ml_eta_s": float(est_tot) if est_tot is not None else 0.0,
                "active_stage_id": None,
                "active_stage_ts": self._job_start_ts[job_id],
            }
            init_logs = [
                f"[{_ts()}] Launching training for '{model_name}'...",
                f"[{_ts()}] Source video: {Path(video_path).name}",
                f"[{_ts()}] Model package: {model_dir}",
            ] + ([f"[{_ts()}] Training ROI: {roi}"] if roi is not None else [])

            self._current_job = {
                "job_id": job_id,
                "status": "preparing",
                "current_epoch": 0,
                "total_epochs": len(stages_list) or wheel_cfg["total_stages"],
                "progress_percent": 0,
                "train_loss": 0.0,
                "accuracy": None,
                "eta_seconds": est_tot,
                "stage_eta_seconds": None,
                "estimated_total_seconds": est_tot,
                "estimated_detector_seconds": int(round(float(est["detector_s"]))) if est.get("detector_s") is not None else None,
                "estimated_sequence_seconds": int(round(float(est["sequence_s"]))) if est.get("sequence_s") is not None else None,
                "stage_name": stages_list[0]["title"] if stages_list else "Preparing",
                "stage_detail": stages_list[0]["description"] if stages_list else "",
                "elapsed_seconds": 0,
                "logs": init_logs,
                "stages": stages_list,
                "selected_video": video_name or Path(video_path).name,
                "model_name": model_name,
                "model_kind": wheel_cfg["kind"],
                "fps": wheel_cfg["fps"],
                "prompt": prompt,
                "roi": roi,
                "detected_objects": [],
                "detect_warnings": [],
                "output_dir": str(model_dir),
                "created_at": datetime.utcnow().isoformat(),
                "steps": payload.get("steps") or [],
            }
            store.upsert_session(self._current_job)
            self._stop_event.clear()

            self._worker_thread = threading.Thread(
                target=self._run_training,
                args=(job_id, video_path, prompt, model_name, session_dir, model_dir, roi),
                daemon=True,
            )
            self._worker_thread.start()
            return {"job": dict(self._current_job)}

    def stop_training(self, job_id: str) -> Dict[str, Any]:
        snapshot, worker = None, None
        with self._lock:
            if not self._current_job:
                app_state.exit_training()
                persisted = store.get_job_by_id(job_id) if job_id else None
                if persisted:
                    persisted["status"] = "stopped"
                    persisted["eta_seconds"] = 0
                    persisted["stage_eta_seconds"] = 0
                    store.upsert_session(persisted)
                    return {"job": persisted}
                return {"job": {"job_id": job_id, "status": "stopped", "eta_seconds": 0}}
            self._stop_event.set()
            worker = self._worker_thread
            self._current_job["stage_detail"] = "Stopping training cleanly..."
            _append_log(self._current_job, "Training stop requested by user.")

        if worker is not None and worker.is_alive():
            worker.join(timeout=15.0)

        with self._lock:
            if self._current_job:
                self._current_job["status"] = "stopped"
                self._current_job["eta_seconds"] = 0
                self._current_job["stage_eta_seconds"] = 0
                snapshot = dict(self._current_job)
                if snapshot.get("stages"):
                    snapshot["stages"] = [dict(s) for s in snapshot["stages"]]
        if snapshot:
            store.upsert_session(snapshot)
        return {"job": snapshot}

    def _finish_non_ok(
        self,
        job_id: str,
        status: str,
        elapsed: float,
        message: str,
        current_stage: int,
        objects: Optional[List[str]] = None,
        warnings: Optional[List[str]] = None,
    ) -> None:
        snap = None
        with self._lock:
            if self._current_job and self._current_job["job_id"] == job_id:
                job = self._current_job
                if status == "failed":
                    for s in job.get("stages") or []:
                        if s["id"] == current_stage or s["status"] == "active":
                            s["status"] = "failed"
                    job["error"] = message
                    _append_log(job, f"ERROR: {message}")
                job["status"] = status
                job["eta_seconds"] = 0
                job["elapsed_seconds"] = int(round(elapsed))
                if message:
                    job["stage_detail"] = message
                if objects is not None:
                    job["detected_objects"] = objects
                if warnings is not None:
                    job["detect_warnings"] = warnings
                snap = dict(job)
        if snap:
            store.upsert_session(snap)

    def _run_training(
        self,
        job_id: str,
        video_path: str,
        prompt: str,
        model_name: str,
        session_dir: Path,
        model_dir: Path,
        roi: Optional[List[int]] = None,
    ) -> None:
        start_time = self._job_start_ts.get(job_id) or time.time()
        self._job_start_ts[job_id] = start_time
        logger.info(f"[TRAIN] Starting {job_id} -> {model_dir}")

        current_stage = 0
        last_persist = 0.0

        def _handle_progress(ev: Dict[str, Any]) -> None:
            nonlocal current_stage, last_persist
            snapshot = None
            now = time.time()
            with self._lock:
                if self._stop_event.is_set() or not self._current_job or self._current_job["job_id"] != job_id:
                    return
                rt = self._job_runtime.get(job_id)
                current_stage = _apply_ml_event(self._current_job, ev, rt)
                if rt is not None:
                    self._tail_train_log(self._current_job, rt)
                if now - last_persist >= 1.5:
                    snapshot = dict(self._current_job)
                    last_persist = now
            if snapshot:
                store.upsert_session(snapshot)

        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "0")
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            result_data = seqtrain.train(
                input=video_path,
                prompt=prompt,
                session=str(session_dir),
                on_progress=_handle_progress,
                stop_event=self._stop_event,
                roi=roi,
                model_dir=str(model_dir),
                config=ws_util.resolve_external_config_path(),
            )

            elapsed = round(time.time() - start_time, 1)
            status_val = result_data.get("status")
            if status_val == "stopped" or self._stop_event.is_set():
                self._finish_non_ok(
                    job_id,
                    "stopped",
                    result_data.get("elapsed_seconds") or elapsed,
                    str(result_data.get("error") or ""),
                    current_stage,
                )
                return

            det_info = result_data.get("detection") if isinstance(result_data.get("detection"), dict) else {}
            det_objs = list(det_info.get("objects") or [])
            det_warn = list(det_info.get("warnings") or [])

            if status_val != "ok":
                err_msg = result_data.get("error") or f"Training failed (exit code {result_data.get('exit_code')})"
                self._finish_non_ok(job_id, "failed", elapsed, err_msg, current_stage, det_objs, det_warn)
                return

            pkg_dir = Path(str(result_data.get("model_dir") or result_data.get("output_dir") or model_dir)).resolve()
            ml_model_name = str(result_data.get("model_name") or model_name)
            deploy_name = ws_util.preferred_deploy_name(pkg_dir, model_name or ml_model_name)
            self._job_output_dirs[job_id] = pkg_dir

            snap = None
            with self._lock:
                if self._current_job and self._current_job["job_id"] == job_id:
                    job = self._current_job
                    step_checks = result_data.get("action_self_check_steps") or {}
                    ok_s = sum(1 for v in step_checks.values() if isinstance(v, dict) and v.get("status") == "COMPLETED")
                    acc = (
                        round((ok_s / len(step_checks)) * 100.0, 1)
                        if step_checks
                        else (100.0 if result_data.get("self_check") == "NORMAL" else None)
                    )
                    _sync_stages_from_result(job, result_data)
                    job.update(
                        status="completed",
                        current_epoch=len(job.get("stages") or []) or int(job.get("total_epochs") or 0),
                        progress_percent=100,
                        eta_seconds=0,
                        stage_eta_seconds=0,
                        stage_name="Training Completed",
                        stage_detail=f"Self-check: {result_data.get('self_check') or 'OK'}",
                        elapsed_seconds=int(round(result_data.get("elapsed_seconds") or elapsed)),
                        accuracy=acc,
                        model_name=deploy_name,
                        output_dir=str(pkg_dir),
                        self_check=result_data.get("self_check"),
                        completed_at=datetime.utcnow().isoformat(),
                    )
                    if det_objs:
                        job["detected_objects"] = det_objs
                    if det_warn:
                        job["detect_warnings"] = det_warn
                    if result_data.get("steps"):
                        job["steps"] = _steps_from_ml(result_data["steps"])
                    _append_log(job, f"Training completed! Model: '{deploy_name}' | Package: {pkg_dir}")
                    try:
                        ws_util.sync_package_to_home(
                            pkg_dir, _workspace_home_from_package(pkg_dir), ml_model_name, deploy_name=deploy_name
                        )
                    except Exception as sync_err:
                        logger.warning(f"Auto-sync to sequence_train workspace failed: {sync_err}")
                    snap = dict(job)
            if snap:
                store.upsert_session(snap)
        except Exception as e:
            logger.error(f"Training error in {job_id}: {e}", exc_info=True)
            self._finish_non_ok(job_id, "failed", time.time() - start_time, str(e), current_stage)
        finally:
            app_state.exit_training()

    def deploy_model(self, job_id: str) -> Dict[str, Any]:
        """Copy trained model package into active workspace and load it for inference."""
        output_dir: Optional[Path] = None
        job_model_name = ""
        with self._lock:
            if self._current_job and self._current_job.get("job_id") == job_id:
                job_model_name = self._current_job.get("model_name", "")
                if self._current_job.get("output_dir"):
                    output_dir = Path(self._current_job["output_dir"])
        if output_dir is None and job_id:
            output_dir = self._job_output_dirs.get(job_id)

        if job_id and (output_dir is None or not job_model_name):
            row = store.get_job_by_id(job_id)
            if row:
                job_model_name = job_model_name or row.get("model_name", "")
                if output_dir is None and row.get("output_dir"):
                    output_dir = Path(row["output_dir"])

        if not output_dir or not output_dir.is_dir():
            return {"success": False, "message": "Trained model package folder was not found on disk."}

        src_model_name = ""
        if (output_dir / "result.json").is_file():
            try:
                res = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
                src_model_name = str(res.get("model_name") or "").strip()
            except Exception:
                pass
        if not src_model_name and (output_dir / "trained").is_dir():
            for cand in sorted((output_dir / "trained").iterdir()):
                if cand.is_dir() and (cand / "model.json").is_file():
                    src_model_name = cand.name
                    break
        src_model_name = src_model_name or job_model_name
        if not src_model_name:
            return {"success": False, "message": "Trained model name could not be determined."}

        deploy_name = ws_util.preferred_deploy_name(output_dir, job_model_name or src_model_name)
        try:
            home = _workspace_home_from_package(output_dir)
            deployed = ws_util.sync_package_to_home(output_dir, home, src_model_name, deploy_name=deploy_name)
            try:
                if seqinf.active_session_id() is None:
                    seqinf.load(deployed, force=True)
            except Exception as e:
                logger.warning(f"Deferred engine reload during deploy: {e}")
            logger.info(f"[DEPLOY] Deployed trained model '{deployed}' to {home}")
            return {
                "success": True,
                "message": f"Model '{deployed}' successfully deployed as active SOP model.",
                "model_name": deployed,
            }
        except Exception as e:
            logger.error(f"Failed deploying model '{deploy_name}': {e}", exc_info=True)
            return {"success": False, "message": f"Failed to deploy model: {e}"}


training_service = RealTrainingService()
