"""
training_service.py - Lean SOP sequence training orchestrator using sop_sequence 1.0.7.
Calls `sop_sequence.train()` directly with `on_progress`, `on_sop`, `on_log`, and `stop_event`,
persists job history to SQLite, and deploys trained packages into active inference.
"""

import ast
import importlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sop_sequence as ss

from app.core.app_paths import APP_DIR
from app.core.database import Base, SessionLocal, engine
from app.core.logger import setup_logger
from app.ml import app_state
from app.ml import sequence_inference as seqinf
from app.models.training_model import TrainingSession, TrainingSetting

logger = setup_logger("training-service")


def _get_packages_dir() -> Path:
    """Return writable directory for trained model output packages."""
    preferred = APP_DIR / "training_packages"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "sequence_training_packages"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


_RE_PROMPT_STEP = re.compile(r"^\s*(\d+)[.)\]:-]\s*(.+?)\s*$")


def _parse_stage_info(ts_text: str) -> List[Tuple[int, str, str, str]]:
    """Extract STAGE_INFO {idx: (key, title, detail)} directly from wheel train_sequence.py."""
    m = re.search(r"STAGE_INFO\s*=\s*(\{.*?\n\})", ts_text, re.DOTALL)
    if m:
        try:
            raw = ast.literal_eval(m.group(1))
            if isinstance(raw, dict):
                return sorted(
                    ((int(k), str(v[0]), str(v[1]), str(v[2])) for k, v in raw.items() if isinstance(v, tuple) and len(v) >= 3),
                    key=lambda x: x[0],
                )
        except Exception:
            pass
    matches = re.findall(r'@stage\(\s*(\d+)\s*,\s*"([^"]+)"\s*\)', ts_text)
    return sorted(((int(n), key, key, "") for n, key in matches), key=lambda x: x[0])


def _build_stage_list(wheel_cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build ordered stage descriptors from ML's STAGE_INFO definitions."""
    raw_stages = wheel_cfg.get("stages") or []
    return [
        {
            "id": idx,
            "key": key,
            "title": title,
            "description": detail,
            "status": "pending",
            "duration_seconds": None,
            "sub_progress": None,
        }
        for idx, key, title, detail in raw_stages
    ]


def _resolve_external_config_path() -> Optional[str]:
    """Return app/ml/config/config.json (or per-user APP_DIR/config.json) if present on disk."""
    candidates = [
        APP_DIR / "config.json",
        Path(__file__).resolve().parent.parent / "ml" / "config" / "config.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _read_wheel_config() -> Dict[str, Any]:
    """Read training defaults (kind, fps, total_stages, stages) from wheel + external config.json."""
    info: Dict[str, Any] = {"kind": "", "fps": 0.0, "total_stages": 9, "stages": []}
    try:
        import sop_sequence
        pkg_dir = Path(sop_sequence.data_folder)
        cfg_file = pkg_dir / "training" / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            info["kind"] = str(cfg.get("kind") or "").upper()
            info["fps"] = float(cfg.get("fps") or 0.0)
        ext_cfg = _resolve_external_config_path()
        if ext_cfg:
            ext = json.loads(Path(ext_cfg).read_text(encoding="utf-8-sig"))
            if ext.get("kind"):
                info["kind"] = str(ext["kind"]).upper()
            if ext.get("fps") is not None:
                info["fps"] = float(ext["fps"])
        ts_file = pkg_dir / "training" / "train_sequence.py"
        if ts_file.is_file():
            parsed = _parse_stage_info(ts_file.read_text(encoding="utf-8"))
            if parsed:
                info["stages"] = parsed
                info["total_stages"] = max(n for n, *_ in parsed) + 1
    except Exception as e:
        logger.debug(f"Could not read wheel training config: {e}")
    return info


def _detect_runtime_device() -> str:
    """Detect whether PyTorch CUDA is available at runtime instead of assuming a device."""
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def _parse_prompt_steps(prompt: str) -> List[Dict[str, Any]]:
    """Extract initial numbered step entries from the user's SOP prompt (before ML Stage 2 refines them)."""
    parsed: List[Dict[str, Any]] = []
    for raw_line in (prompt or "").splitlines():
        m = _RE_PROMPT_STEP.match(raw_line)
        if m:
            parsed.append(
                {
                    "id": int(m.group(1)),
                    "action_query": m.group(2).strip(),
                    "part": "",
                    "count": 1,
                }
            )
    return parsed


def _format_ts_prefix() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _resolve_workspace_dir(raw_root: Optional[str]) -> Path:
    """Resolve '<raw_root>/sequence_train' cleanly (or default APP_DIR/sequence_train)."""
    cleaned = (raw_root or "").strip()
    if cleaned:
        base = Path(cleaned).expanduser().resolve()
    else:
        base = _get_packages_dir().parent
    if base.name.lower() in {"sequence_train", "sequence_inference"}:
        return base.parent / "sequence_train"
    return base / "sequence_train"


def _safe_model_folder_name(model_name: str, fallback: str) -> str:
    """Convert UI model_name into a clean, safe folder name avoiding inference system dirs."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (model_name or "").strip()).strip("._-")
    if not cleaned or cleaned.lower() in {"trained", "weights", "outputs", "specs"}:
        return fallback
    return cleaned


def _resolve_model_output_dir(workspace: Path, model_name: str, fallback_id: str) -> Path:
    """Resolve '<workspace>/<Model_Name>', versioning cleanly only if a completed package exists."""
    folder_name = _safe_model_folder_name(model_name, fallback_id)
    cand = workspace / folder_name
    if not cand.exists():
        return cand
    res_file = cand / "result.json"
    if res_file.is_file():
        try:
            prev = json.loads(res_file.read_text(encoding="utf-8"))
            if prev.get("status") != "ok":
                return cand
        except Exception:
            pass
    idx = 2
    while (workspace / f"{folder_name}_{idx}").exists():
        idx += 1
    return workspace / f"{folder_name}_{idx}"


def _ensure_inference_workspace(workspace: Path) -> None:
    """Ensure <workspace> has trained/, weights/, and models.json so inference can run directly from it."""
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "trained").mkdir(parents=True, exist_ok=True)
    (workspace / "weights" / "detectors").mkdir(parents=True, exist_ok=True)
    try:
        import sop_sequence
        pkg_dir = Path(sop_sequence.data_folder)
        if not (workspace / "models.json").is_file() and (pkg_dir / "models.json").is_file():
            shutil.copy2(pkg_dir / "models.json", workspace / "models.json")
        src_weights = pkg_dir / "weights"
        if src_weights.is_dir():
            for item in src_weights.iterdir():
                if item.is_file():
                    dst = workspace / "weights" / item.name
                    if not dst.exists():
                        shutil.copy2(item, dst)
            src_det = src_weights / "detectors"
            if src_det.is_dir():
                for pt in src_det.glob("*.pt"):
                    dst_pt = workspace / "weights" / "detectors" / pt.name
                    if not dst_pt.exists():
                        shutil.copy2(pt, dst_pt)
    except Exception as e:
        logger.warning(f"Could not seed inference assets into {workspace}: {e}")


class RealTrainingService:
    """Orchestrates sop_sequence 1.0.7 training via sop_sequence.train() callbacks."""

    def __init__(self):
        self._lock = threading.Lock()
        self._current_job: Optional[Dict[str, Any]] = None
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._job_output_dirs: Dict[str, Path] = {}
        self._job_start_ts: Dict[str, float] = {}
        self._detection_setup: Optional[Dict[str, Any]] = None
        self._ensure_table()

    def get_external_config_path(self) -> Optional[str]:
        return _resolve_external_config_path()

    def check_detection_setup(self, refresh: bool = False) -> Dict[str, Any]:
        """Run sop_sequence.train.check_setup(config=...) to verify detection environment readiness."""
        if self._detection_setup is not None and not refresh:
            return dict(self._detection_setup)
        cfg_path = self.get_external_config_path()
        try:
            tm = importlib.import_module("sop_sequence.train")
            res = dict(tm.check_setup(config=cfg_path))
        except Exception as e:
            res = {"ok": False, "message": f"Failed checking detection setup: {e}"}
        if cfg_path:
            res.setdefault("external_config", cfg_path)
        self._detection_setup = res
        return dict(res)

    def get_default_output_dir(self) -> str:
        return str(_get_packages_dir().parent)

    def get_saved_output_root(self) -> str:
        db = SessionLocal()
        try:
            row = db.query(TrainingSetting).filter(TrainingSetting.key == "output_root").first()
            return (row.value or "").strip() if row else ""
        except Exception:
            return ""
        finally:
            db.close()

    def get_effective_workspace(self, raw_root: Optional[str] = None) -> Path:
        root = (raw_root if raw_root is not None else self.get_saved_output_root()).strip()
        return _resolve_workspace_dir(root)

    def set_saved_output_root(self, raw_root: str) -> Dict[str, Any]:
        cleaned = (raw_root or "").strip()
        try:
            ws = _resolve_workspace_dir(cleaned)
            _ensure_inference_workspace(ws)
            db = SessionLocal()
            try:
                row = db.query(TrainingSetting).filter(TrainingSetting.key == "output_root").first()
                if row is None:
                    row = TrainingSetting(key="output_root", value=cleaned)
                    db.add(row)
                else:
                    row.value = cleaned
                db.commit()
            finally:
                db.close()
            if cleaned:
                seqinf.set_data_home(str(ws))
            else:
                seqinf.set_data_home(None)
            from app.core.app_paths import get_inference_base_dir
            inf_dir = get_inference_base_dir()
            return {
                "ok": True,
                "saved_output_dir": cleaned,
                "workspace_dir": str(ws),
                "inference_dir": str(inf_dir),
            }
        except Exception as e:
            logger.error(f"Failed setting output folder '{raw_root}': {e}")
            return {"ok": False, "error": f"Cannot prepare output folder: {e}"}

    def get_wheel_config(self) -> Dict[str, Any]:
        return _read_wheel_config()

    def _ensure_table(self) -> None:
        try:
            Base.metadata.create_all(bind=engine)
            with engine.connect() as conn:
                cols = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(training_sessions)").fetchall()}
                if "output_dir" not in cols:
                    conn.exec_driver_sql("ALTER TABLE training_sessions ADD COLUMN output_dir TEXT DEFAULT ''")
                    conn.commit()
        except Exception as e:
            logger.warning(f"Failed to ensure training_sessions table: {e}")

    def _upsert_session(self, job: Dict[str, Any]) -> None:
        db = SessionLocal()
        try:
            row = db.query(TrainingSession).filter(TrainingSession.job_id == job["job_id"]).first()
            if row is None:
                row = TrainingSession(
                    job_id=job["job_id"],
                    model_name=job.get("model_name", ""),
                    prompt=job.get("prompt", ""),
                    dataset_video_name=job.get("selected_video"),
                    base_detector=job.get("base_detector", ""),
                    epochs=int(job.get("total_epochs") or 0),
                    batch_size=int(job.get("batch_size") or 0),
                    learning_rate=float(job.get("learning_rate") or 0.0),
                    device=job.get("device") or "",
                )
                db.add(row)

            row.model_name = job.get("model_name", row.model_name)
            row.status = job.get("status", "idle")
            row.current_epoch = int(job.get("current_epoch") or 0)
            row.progress_percent = int(job.get("progress_percent") or 0)
            row.train_loss = float(job.get("train_loss") or 0.0)
            row.val_loss = float(job.get("val_loss") or 0.0)
            row.accuracy = float(job.get("accuracy") or 0.0)
            row.eta_seconds = int(job.get("eta_seconds") or 0)
            row.elapsed_seconds = int(job.get("elapsed_seconds") or 0)
            row.steps_json = json.dumps(job.get("steps", []))
            row.logs_json = json.dumps(job.get("logs", [])[-300:])
            row.metrics_json = json.dumps(job.get("metrics_history", []))
            row.output_dir = str(job.get("output_dir") or "")
            if job.get("completed_at"):
                try:
                    row.completed_at = datetime.fromisoformat(str(job["completed_at"]).replace("Z", ""))
                except Exception:
                    row.completed_at = datetime.utcnow()

            db.commit()
        except Exception as e:
            logger.error(f"DB error saving training session {job.get('job_id')}: {e}")
            db.rollback()
        finally:
            db.close()

    def _row_to_job_dict(self, row: TrainingSession) -> Dict[str, Any]:
        return {
            "job_id": row.job_id,
            "status": row.status,
            "current_epoch": row.current_epoch,
            "total_epochs": row.epochs,
            "progress_percent": row.progress_percent,
            "train_loss": row.train_loss,
            "val_loss": row.val_loss if row.val_loss else None,
            "accuracy": row.accuracy if (row.status == "completed" or row.accuracy) else None,
            "eta_seconds": row.eta_seconds,
            "elapsed_seconds": row.elapsed_seconds,
            "logs": json.loads(row.logs_json or "[]"),
            "metrics_history": json.loads(row.metrics_json or "[]"),
            "steps": json.loads(row.steps_json or "[]"),
            "selected_video": row.dataset_video_name,
            "model_name": row.model_name,
            "prompt": row.prompt,
            "output_dir": getattr(row, "output_dir", "") or "",
            "created_at": row.created_at.isoformat() if row.created_at else datetime.utcnow().isoformat(),
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
        }

    def get_current_job(self, job_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self._current_job is not None and (not job_id or self._current_job.get("job_id") == job_id):
                snap = dict(self._current_job)
                if snap.get("status") in ("preparing", "training", "evaluating"):
                    st_ts = self._job_start_ts.get(snap["job_id"])
                    if st_ts:
                        live_elapsed = max(0, int(time.time() - st_ts))
                        snap["elapsed_seconds"] = max(snap.get("elapsed_seconds", 0), live_elapsed)
                if snap.get("stages"):
                    snap["stages"] = [dict(s) for s in snap["stages"]]
                return snap

        if job_id:
            db = SessionLocal()
            try:
                row = db.query(TrainingSession).filter(TrainingSession.job_id == job_id).first()
                if row:
                    return self._row_to_job_dict(row)
            finally:
                db.close()

        wheel_cfg = _read_wheel_config()
        return {
            "job_id": "",
            "status": "idle",
            "current_epoch": 0,
            "total_epochs": wheel_cfg["total_stages"],
            "progress_percent": 0,
            "train_loss": 0.0,
            "val_loss": None,
            "accuracy": None,
            "eta_seconds": 0,
            "elapsed_seconds": 0,
            "logs": ["[System] Training engine idle. Record or upload a demonstration video to start."],
            "metrics_history": [],
            "steps": [],
            "selected_video": None,
            "model_name": "",
            "model_kind": wheel_cfg["kind"],
            "fps": wheel_cfg["fps"],
            "created_at": datetime.utcnow().isoformat(),
        }

    def reset_current_job(self) -> Dict[str, Any]:
        """Clear a finished/failed/stopped job from active status so UI can return to setup."""
        with self._lock:
            if self._worker_thread and self._worker_thread.is_alive():
                return {"error": "Cannot reset while training is actively running", "busy": True}
            self._current_job = None
        return self.get_current_job()

    def get_history(self) -> List[Dict[str, Any]]:
        db = SessionLocal()
        try:
            rows = (
                db.query(TrainingSession)
                .order_by(TrainingSession.created_at.desc())
                .limit(50)
                .all()
            )
            results: List[Dict[str, Any]] = []
            for row in rows:
                steps = json.loads(row.steps_json or "[]")
                results.append(
                    {
                        "job_id": row.job_id,
                        "model_name": row.model_name,
                        "prompt": row.prompt,
                        "dataset_video_name": row.dataset_video_name,
                        "epochs": row.epochs,
                        "final_accuracy": row.accuracy,
                        "final_loss": row.train_loss,
                        "status": row.status,
                        "created_at": row.created_at.isoformat() if row.created_at else "",
                        "duration_seconds": row.elapsed_seconds,
                        "steps_count": len(steps),
                    }
                )
            return results
        finally:
            db.close()

    def _resolve_detector_weights(self, base_detector: str) -> Optional[Path]:
        """Resolve a user-selected YOLO .pt weights file from the sop_sequence wheel.
        Returns None when base_detector is empty ('Auto') so train.py uses wheel models.json directly.
        """
        want = (base_detector or "").strip()
        if not want:
            return None
        if os.path.isfile(want):
            return Path(want).resolve()
        try:
            import sop_sequence
            pkg_dir = Path(sop_sequence.data_folder)
            models_file = pkg_dir / "models.json"
            if models_file.is_file():
                entries = json.loads(models_file.read_text(encoding="utf-8"))
                want_low = want.lower()
                for e in entries:
                    name = str(e.get("name", "")).lower()
                    stem = Path(str(e.get("path", ""))).stem.lower()
                    if want_low == name or want_low in name or (stem and stem in want_low):
                        cand = pkg_dir / str(e["path"])
                        if cand.is_file():
                            return cand.resolve()
        except Exception as e:
            logger.warning(f"Could not resolve detector weights from sop_sequence wheel: {e}")
        return None

    def _resolve_video_path(self, payload: Dict[str, Any]) -> Optional[str]:
        explicit = (payload.get("video_path") or "").strip()
        if explicit and os.path.isfile(explicit):
            return os.path.abspath(explicit)

        # Fallback: look up active video session by filename if uploaded via video_router
        vid_name = (payload.get("dataset_video_name") or "").strip()
        if vid_name:
            try:
                from app.ml.video_inference_service import video_inference_service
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
            model_name = (payload.get("model_name") or "").strip() or f"SOP_Model_{int(time.time())}"
            prompt = (payload.get("prompt") or "").strip()
            base_detector = (payload.get("base_detector") or "").strip()
            steps = _parse_prompt_steps(prompt) or (payload.get("steps") or [])
            video_name = payload.get("dataset_video_name") or ""

            if not prompt:
                return {"error": "Training Prompt is required"}

            video_path = self._resolve_video_path(payload)
            if not video_path:
                return {"error": "Training video file not found on disk. Please upload or record a video first."}

            weights_path = self._resolve_detector_weights(base_detector)

            if not app_state.try_enter_training(job_id):
                active_kind = app_state.get_active_inference_kind()
                return {
                    "error": f"GPU is currently in use by {active_kind or 'another process'} -- stop inference before starting training",
                    "busy": True,
                }

            custom_out = (payload.get("output_dir") or "").strip()
            saved_out = self.get_saved_output_root()
            chosen_root = custom_out or saved_out

            if custom_out and custom_out != saved_out:
                save_res = self.set_saved_output_root(custom_out)
                if not save_res.get("ok"):
                    app_state.exit_training()
                    return {"error": save_res.get("error", f"Invalid output directory '{custom_out}'")}

            try:
                workspace_dir = _resolve_workspace_dir(chosen_root)
                _ensure_inference_workspace(workspace_dir)
                output_dir = _resolve_model_output_dir(workspace_dir, model_name, job_id)
                output_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                app_state.exit_training()
                return {"error": f"Cannot prepare training folder: {e}"}

            self._job_output_dirs[job_id] = output_dir

            init_logs = [
                f"[{_format_ts_prefix()}] Launching sop_sequence wheel training for '{model_name}'...",
                f"[{_format_ts_prefix()}] Source video: {Path(video_path).name}",
                f"[{_format_ts_prefix()}] Workspace (train & infer): {workspace_dir}",
                f"[{_format_ts_prefix()}] Model output folder: {output_dir}",
            ]
            if weights_path:
                init_logs.append(f"[{_format_ts_prefix()}] Detector weights (selected): {weights_path.name}")
            else:
                init_logs.append(f"[{_format_ts_prefix()}] Detector weights: Auto (wheel models.json)")

            wheel_cfg = _read_wheel_config()
            stages_list = _build_stage_list(wheel_cfg)
            total_stages = max(1, len(stages_list) or wheel_cfg["total_stages"])
            self._job_start_ts[job_id] = time.time()
            initial_job = {
                "job_id": job_id,
                "status": "preparing",
                "current_epoch": 0,
                "total_epochs": total_stages,
                "progress_percent": 0,
                "train_loss": 0.0,
                "val_loss": None,
                "accuracy": None,
                "eta_seconds": None,
                "stage_eta_seconds": None,
                "stage_name": stages_list[0]["title"] if stages_list else "Preparing",
                "stage_detail": stages_list[0]["description"] if stages_list else "",
                "elapsed_seconds": 0,
                "logs": init_logs,
                "metrics_history": [],
                "stages": stages_list,
                "selected_video": video_name or Path(video_path).name,
                "model_name": model_name,
                "model_kind": wheel_cfg["kind"],
                "fps": wheel_cfg["fps"],
                "prompt": prompt,
                "base_detector": weights_path.name if weights_path else base_detector,
                "batch_size": 0,
                "learning_rate": 0.0,
                "device": _detect_runtime_device(),
                "output_dir": str(output_dir),
                "created_at": datetime.utcnow().isoformat(),
                "steps": steps,
            }

            self._current_job = initial_job
            self._upsert_session(initial_job)
            self._stop_event.clear()

            self._worker_thread = threading.Thread(
                target=self._run_training,
                args=(job_id, video_path, output_dir, weights_path, prompt, model_name),
                daemon=True,
            )
            self._worker_thread.start()

            return {"job": dict(self._current_job)}

    def stop_training(self, job_id: str) -> Dict[str, Any]:
        snapshot = None
        worker = None
        with self._lock:
            if not self._current_job:
                return {"status": "not_running"}
            self._stop_event.set()
            worker = self._worker_thread
            self._current_job["status"] = "stopped"
            self._current_job["logs"].append(f"[{_format_ts_prefix()}] Training stop requested by user.")
            snapshot = dict(self._current_job)

        if worker is not None and worker.is_alive():
            worker.join(timeout=8.0)

        if snapshot:
            self._upsert_session(snapshot)
        return {"job": snapshot}

    def _apply_ml_event(self, job: Dict[str, Any], ev: Dict[str, Any], metric_step_idx: int) -> Tuple[int, int]:
        """Update job state directly from a structured sop_sequence 1.0.7 progress event."""
        kind = ev.get("kind")
        stages_arr = job.get("stages") or []
        st_num = ev.get("stage") if isinstance(ev.get("stage"), int) else job.get("current_epoch", 0)

        if ev.get("overall_pct") is not None:
            job["progress_percent"] = max(job.get("progress_percent", 0), min(99, int(round(float(ev["overall_pct"])))))
        if ev.get("elapsed_s") is not None:
            job["elapsed_seconds"] = int(round(float(ev["elapsed_s"])))
        if "eta_s" in ev:
            job["eta_seconds"] = int(round(float(ev["eta_s"]))) if ev["eta_s"] is not None else None
        if "stage_eta_s" in ev:
            job["stage_eta_seconds"] = int(round(float(ev["stage_eta_s"]))) if ev["stage_eta_s"] is not None else None
        if ev.get("stage_name"):
            job["stage_name"] = str(ev["stage_name"])
        if ev.get("message") or ev.get("stage_detail"):
            job["stage_detail"] = str(ev.get("message") or ev.get("stage_detail"))

        if kind == "stage_started":
            job["current_epoch"] = st_num
            for s in stages_arr:
                if s["id"] < st_num and s["status"] != "done":
                    s["status"] = "done"
                elif s["id"] == st_num:
                    s["status"] = "active"
                    s["sub_progress"] = 0
                    if ev.get("stage_name"):
                        s["title"] = str(ev["stage_name"])
                    if ev.get("stage_detail"):
                        s["description"] = str(ev["stage_detail"])
            if st_num >= 3:
                job["status"] = "evaluating" if st_num == 7 else "training"
        elif kind == "stage_done":
            for s in stages_arr:
                if s["id"] <= st_num:
                    s["status"] = "done"
                    s["sub_progress"] = 100
                    if s["id"] == st_num and ev.get("seconds") is not None:
                        s["duration_seconds"] = round(float(ev["seconds"]), 1)
            job["current_epoch"] = st_num + 1
            if ev.get("steps"):
                job["steps"] = [
                    {
                        "id": s.get("id", idx + 1),
                        "action_query": s.get("label") or f"Step {idx + 1}",
                        "part": s.get("object") or "",
                        "count": 1,
                    }
                    for idx, s in enumerate(ev["steps"])
                ]
        elif kind == "sop_ready" and ev.get("steps"):
            job["steps"] = [
                {
                    "id": s.get("id", idx + 1),
                    "action_query": s.get("label") or f"Step {idx + 1}",
                    "part": s.get("object") or "",
                    "count": 1,
                }
                for idx, s in enumerate(ev["steps"])
            ]
        elif kind == "scan":
            pct = ev.get("scan_pct") if ev.get("scan_pct") is not None else ev.get("stage_pct")
            if pct is not None:
                st_obj = next((s for s in stages_arr if s["id"] == st_num), None)
                if st_obj:
                    st_obj["sub_progress"] = int(round(float(pct)))
        elif kind == "iter":
            kind_tag = str(ev.get("model") or "TCN")
            it_num = int(ev.get("iter") or 0)
            loss_val = round(float(ev.get("loss") or 0.0), 4)
            if kind_tag.upper() in ("TCN", "LSTR"):
                job["model_kind"] = kind_tag.upper()
            job["train_loss"] = loss_val
            if ev.get("stage_pct") is not None:
                st_obj = next((s for s in stages_arr if s["id"] == st_num), None)
                if st_obj:
                    st_obj["sub_progress"] = int(round(float(ev["stage_pct"])))
            metric_step_idx += 1
            job["metrics_history"].append(
                {
                    "epoch": metric_step_idx,
                    "iter": it_num,
                    "label": f"{kind_tag} iter {it_num}",
                    "train_loss": loss_val,
                    "val_loss": None,
                    "accuracy": None,
                    "step_accuracy": None,
                    "timestamp": int(time.time()),
                }
            )
        return st_num, metric_step_idx

    def _run_training(
        self,
        job_id: str,
        video_path: str,
        output_dir: Path,
        weights_path: Optional[Path],
        prompt: str,
        model_name: str,
    ) -> None:
        start_time = self._job_start_ts.get(job_id) or time.time()
        self._job_start_ts[job_id] = start_time

        logger.info(f"[TRAIN] Calling sop_sequence.train() for {job_id} -> {output_dir}")
        current_stage = 0
        metric_step_idx = 0
        last_persist = 0.0

        def _on_progress(ev: Dict[str, Any]) -> None:
            nonlocal current_stage, metric_step_idx, last_persist
            snapshot = None
            now = time.time()
            with self._lock:
                if not self._current_job or self._current_job["job_id"] != job_id:
                    return
                job = self._current_job
                current_stage, metric_step_idx = self._apply_ml_event(job, ev, metric_step_idx)
                if now - last_persist >= 1.5:
                    snapshot = dict(job)
                    last_persist = now
            if snapshot:
                self._upsert_session(snapshot)

        def _on_sop(sop: Dict[str, Any]) -> None:
            steps = (sop or {}).get("steps") or []
            if not steps:
                return
            with self._lock:
                if not self._current_job or self._current_job["job_id"] != job_id:
                    return
                self._current_job["steps"] = [
                    {
                        "id": s.get("id", idx + 1),
                        "action_query": s.get("label") or f"Step {idx + 1}",
                        "part": s.get("object") or "",
                        "count": 1,
                    }
                    for idx, s in enumerate(steps)
                ]

        def _on_log(line: str) -> None:
            if not line or not str(line).strip():
                return
            with self._lock:
                if not self._current_job or self._current_job["job_id"] != job_id:
                    return
                job = self._current_job
                job["elapsed_seconds"] = int(time.time() - start_time)
                job["logs"].append(str(line).rstrip("\r\n"))
                if len(job["logs"]) > 400:
                    job["logs"] = job["logs"][-400:]

        try:
            ml_train = importlib.import_module("sop_sequence.train").train
            result_data = ml_train(
                input=video_path,
                output_dir=str(output_dir),
                weights=str(weights_path) if (weights_path and weights_path.is_file()) else None,
                prompt=prompt,
                name=model_name,
                config=self.get_external_config_path(),
                on_progress=_on_progress,
                on_sop=_on_sop,
                on_log=_on_log,
                stop_event=self._stop_event,
            ) or {}

            elapsed_total = round(time.time() - start_time, 1)
            status_val = result_data.get("status")
            if status_val == "stopped" or self._stop_event.is_set():
                stopped_snapshot = None
                with self._lock:
                    if self._current_job and self._current_job["job_id"] == job_id:
                        job = self._current_job
                        job["status"] = "stopped"
                        job["eta_seconds"] = 0
                        job["elapsed_seconds"] = int(round(result_data.get("elapsed_seconds") or elapsed_total))
                        if result_data.get("error"):
                            job["stage_detail"] = str(result_data["error"])
                        stopped_snapshot = dict(job)
                if stopped_snapshot:
                    self._upsert_session(stopped_snapshot)
                return

            final_snapshot = None
            with self._lock:
                if self._current_job and self._current_job["job_id"] == job_id:
                    job = self._current_job
                    if status_val == "ok":
                        step_checks = result_data.get("action_self_check_steps") or {}
                        total_s = len(step_checks)
                        ok_s = sum(1 for v in step_checks.values() if isinstance(v, dict) and v.get("status") == "COMPLETED")
                        if total_s > 0:
                            acc: Optional[float] = round((ok_s / total_s) * 100.0, 1)
                        elif result_data.get("self_check") == "NORMAL":
                            acc = 100.0
                        else:
                            acc = None

                        total_stages = int(job.get("total_epochs") or 9)
                        stage_secs = result_data.get("stage_seconds") or {}
                        for s in job.get("stages") or []:
                            s["status"] = "done"
                            s["sub_progress"] = 100
                            sec_val = stage_secs.get(f"{s['id']} {s['key']}")
                            if sec_val is not None:
                                s["duration_seconds"] = round(float(sec_val), 1)
                        job["status"] = "completed"
                        job["current_epoch"] = total_stages
                        job["progress_percent"] = 100
                        job["eta_seconds"] = 0
                        job["stage_name"] = "Training Completed"
                        job["stage_detail"] = f"Self-check: {result_data.get('self_check') or 'OK'}"
                        job["elapsed_seconds"] = int(round(result_data.get("elapsed_seconds") or elapsed_total))
                        job["accuracy"] = acc
                        job["model_name"] = result_data.get("model_name") or model_name
                        job["self_check"] = result_data.get("self_check")
                        if result_data.get("steps"):
                            job["steps"] = [
                                {
                                    "id": s.get("id", idx + 1),
                                    "action_query": s.get("label") or f"Step {idx + 1}",
                                    "part": s.get("object") or "",
                                    "count": 1,
                                }
                                for idx, s in enumerate(result_data["steps"])
                            ]
                        job["completed_at"] = datetime.utcnow().isoformat()
                        job["logs"].append(
                            f"[{_format_ts_prefix()}] Training completed! Model: '{job['model_name']}' | Self-check: {job.get('self_check')}"
                        )
                        try:
                            if output_dir.parent.name.lower() == "sequence_train":
                                ws = output_dir.parent
                                _ensure_inference_workspace(ws)
                                src_m = output_dir / "trained" / job["model_name"]
                                if src_m.is_dir():
                                    shutil.copytree(src_m, ws / "trained" / job["model_name"], dirs_exist_ok=True)
                                    (ws / "trained" / "active_model.txt").write_text(job["model_name"], encoding="utf-8")
                                    seqinf.set_data_home(str(ws))
                        except Exception as sync_err:
                            logger.warning(f"Auto-sync to sequence_train workspace failed: {sync_err}")
                    else:
                        err_msg = result_data.get("error") or f"Training failed (exit code {result_data.get('exit_code')})"
                        for s in job.get("stages") or []:
                            if s["id"] == current_stage:
                                s["status"] = "failed"
                        job["status"] = "failed"
                        job["eta_seconds"] = 0
                        job["elapsed_seconds"] = int(round(elapsed_total))
                        job["error"] = err_msg
                        job["stage_detail"] = err_msg
                        job["logs"].append(f"[{_format_ts_prefix()}] ERROR: {err_msg}")
                    final_snapshot = dict(job)

            if final_snapshot:
                self._upsert_session(final_snapshot)

        except Exception as e:
            logger.error(f"Training error in {job_id}: {e}", exc_info=True)
            err_snapshot = None
            with self._lock:
                if self._current_job and self._current_job["job_id"] == job_id:
                    self._current_job["status"] = "failed"
                    self._current_job["error"] = str(e)
                    self._current_job["logs"].append(f"[{_format_ts_prefix()}] Training error: {e}")
                    err_snapshot = dict(self._current_job)
            if err_snapshot:
                self._upsert_session(err_snapshot)
        finally:
            app_state.exit_training()

    def deploy_model(self, job_id: str) -> Dict[str, Any]:
        """Copies trained model package into active SOP_MONITOR_HOME and loads it for inference."""
        output_dir = None
        model_name = "trained_model"

        with self._lock:
            if self._current_job and self._current_job.get("job_id") == job_id:
                model_name = self._current_job.get("model_name", model_name)
                if self._current_job.get("output_dir"):
                    output_dir = Path(self._current_job["output_dir"])

        if output_dir is None and job_id:
            output_dir = self._job_output_dirs.get(job_id)

        db = SessionLocal()
        try:
            row = db.query(TrainingSession).filter(TrainingSession.job_id == job_id).first() if job_id else None
            if row:
                if model_name == "trained_model" and row.model_name:
                    model_name = row.model_name
                if output_dir is None and getattr(row, "output_dir", ""):
                    output_dir = Path(row.output_dir)
        finally:
            db.close()

        if output_dir is None and job_id:
            output_dir = _get_packages_dir() / job_id

        # Check result.json inside the trained package directory
        if output_dir and (output_dir / "result.json").is_file():
            try:
                res = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
                model_name = res.get("model_name") or model_name
            except Exception:
                pass

        # Copy trained/<model_name> + weights + models.json into unified workspace SOP_MONITOR_HOME
        if output_dir and output_dir.is_dir():
            src_model_dir = output_dir / "trained" / model_name
            if not src_model_dir.is_dir():
                return {"success": False, "message": f"Trained model folder not found: {src_model_dir}"}

            try:
                # If package lives inside a sequence_train workspace, make that workspace active inference home
                if output_dir.parent.name.lower() == "sequence_train":
                    home = output_dir.parent
                    _ensure_inference_workspace(home)
                    seqinf.set_data_home(str(home))
                else:
                    home = Path(seqinf.prepare_environment()["home"])
                (home / "trained").mkdir(parents=True, exist_ok=True)
                (home / "weights" / "detectors").mkdir(parents=True, exist_ok=True)

                # Copy trained model directory
                dst_model_dir = home / "trained" / model_name
                shutil.copytree(src_model_dir, dst_model_dir, dirs_exist_ok=True)

                # Copy detector weights
                src_det_dir = output_dir / "weights" / "detectors"
                if src_det_dir.is_dir():
                    for pt_file in src_det_dir.glob("*.pt"):
                        dst_pt = home / "weights" / "detectors" / pt_file.name
                        if not dst_pt.exists():
                            shutil.copy2(pt_file, dst_pt)

                # Copy any shared weight/backbone assets dynamically if missing in active home
                src_weights_dir = output_dir / "weights"
                if src_weights_dir.is_dir():
                    for wfile in src_weights_dir.iterdir():
                        if wfile.is_file():
                            dst_w = home / "weights" / wfile.name
                            if not dst_w.exists():
                                shutil.copy2(wfile, dst_w)

                # Merge models.json entries without duplicating existing names
                src_mj = output_dir / "models.json"
                dst_mj = home / "models.json"
                if src_mj.is_file():
                    src_entries = json.loads(src_mj.read_text(encoding="utf-8"))
                    dst_entries = json.loads(dst_mj.read_text(encoding="utf-8")) if dst_mj.is_file() else []
                    existing_names = {e.get("name") for e in dst_entries}
                    for entry in src_entries:
                        if entry.get("name") not in existing_names:
                            dst_entries.append(entry)
                            existing_names.add(entry.get("name"))
                    dst_mj.write_text(json.dumps(dst_entries, indent=1), encoding="utf-8")

                # Set as active model
                (home / "trained" / "active_model.txt").write_text(model_name, encoding="utf-8")

                # Hot-load into inference engine if GPU isn't currently locked by another session
                try:
                    eng = seqinf.get_engine()
                    if eng.active_session_id is None:
                        eng.load(model_name, force=True)
                except Exception as e:
                    logger.warning(f"Deferred engine reload during deploy: {e}")

                logger.info(f"[DEPLOY] Deployed trained model '{model_name}' to {home}")
            except Exception as e:
                logger.error(f"Failed deploying model '{model_name}': {e}", exc_info=True)
                return {"success": False, "message": f"Failed to deploy model: {e}"}

        return {
            "success": True,
            "message": f"Model '{model_name}' successfully deployed as active SOP model.",
            "model_name": model_name,
        }


training_service = RealTrainingService()
