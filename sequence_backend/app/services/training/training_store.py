"""SQLite persistence helpers for training sessions and workspace settings."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.core.database import Base, SessionLocal, engine
from app.core.logger import setup_logger
from app.models.training_model import TrainingSession, TrainingSetting

logger = setup_logger("training-store")


def ensure_tables() -> None:
    """Create training SQLite tables and add output_dir column if absent."""
    try:
        Base.metadata.create_all(bind=engine)
        with engine.connect() as conn:
            cols = {r[1] for r in conn.exec_driver_sql("PRAGMA table_info(training_sessions)").fetchall()}
            if "output_dir" not in cols:
                conn.exec_driver_sql("ALTER TABLE training_sessions ADD COLUMN output_dir TEXT DEFAULT ''")
                conn.commit()
    except Exception as e:
        logger.warning(f"Failed to ensure training_sessions table: {e}")


def get_setting(key: str, default: str = "") -> str:
    """Fetch a persisted setting value from SQLite training_settings."""
    db = SessionLocal()
    try:
        row = db.query(TrainingSetting).filter(TrainingSetting.key == key).first()
        return (row.value or "").strip() if row else default
    except Exception:
        return default
    finally:
        db.close()


def save_setting(key: str, value: str) -> None:
    """Persist a key/value setting into SQLite training_settings."""
    db = SessionLocal()
    try:
        row = db.query(TrainingSetting).filter(TrainingSetting.key == key).first()
        if row is None:
            db.add(TrainingSetting(key=key, value=value))
        else:
            row.value = value
        db.commit()
    finally:
        db.close()


def get_saved_output_root() -> str:
    """Fetch saved output_root directory setting from SQLite."""
    return get_setting("output_root", "")


def save_output_root(cleaned: str) -> None:
    """Persist output_root directory setting into SQLite."""
    save_setting("output_root", cleaned)


def get_bool_pref(key: str, default: bool = True) -> bool:
    """Fetch a boolean preference from SQLite training_settings."""
    raw = get_setting(key, "")
    if not raw:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def save_bool_pref(key: str, enabled: bool) -> None:
    """Persist a boolean preference into SQLite training_settings."""
    save_setting(key, "true" if enabled else "false")


def upsert_session(job: Dict[str, Any]) -> None:
    """Insert or update a training session record in SQLite."""
    db = SessionLocal()
    try:
        row = db.query(TrainingSession).filter(TrainingSession.job_id == job["job_id"]).first()
        if row is None:
            row = TrainingSession(
                job_id=job["job_id"],
                model_name=job.get("model_name", ""),
                prompt=job.get("prompt", ""),
                dataset_video_name=job.get("selected_video"),
                epochs=int(job.get("total_epochs") or 0),
            )
            db.add(row)

        row.model_name = job.get("model_name", row.model_name)
        row.status = job.get("status", "idle")
        row.current_epoch = int(job.get("current_epoch") or 0)
        row.progress_percent = int(job.get("progress_percent") or 0)
        row.train_loss = float(job.get("train_loss") or 0.0)
        row.accuracy = float(job.get("accuracy") or 0.0)
        row.eta_seconds = int(job.get("eta_seconds") or 0)
        row.elapsed_seconds = int(job.get("elapsed_seconds") or 0)
        row.steps_json = json.dumps(job.get("steps", []))
        row.logs_json = json.dumps((job.get("logs") or [])[-300:])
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


def get_job_by_id(job_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single persisted job dictionary by job_id."""
    db = SessionLocal()
    try:
        row = db.query(TrainingSession).filter(TrainingSession.job_id == job_id).first()
        if not row:
            return None
        return {
            "job_id": row.job_id,
            "status": row.status,
            "current_epoch": row.current_epoch,
            "total_epochs": row.epochs,
            "progress_percent": row.progress_percent,
            "train_loss": row.train_loss,
            "accuracy": row.accuracy if (row.status == "completed" or row.accuracy) else None,
            "eta_seconds": row.eta_seconds,
            "elapsed_seconds": row.elapsed_seconds,
            "logs": json.loads(row.logs_json or "[]"),
            "steps": json.loads(row.steps_json or "[]"),
            "selected_video": row.dataset_video_name,
            "model_name": row.model_name,
            "prompt": row.prompt,
            "output_dir": getattr(row, "output_dir", "") or "",
            "created_at": row.created_at.isoformat() if row.created_at else datetime.utcnow().isoformat(),
            "completed_at": row.completed_at.isoformat() if row.completed_at else None,
        }
    finally:
        db.close()


def get_history(limit: int = 50) -> List[Dict[str, Any]]:
    """Return recent training run summaries ordered newest-first."""
    db = SessionLocal()
    try:
        rows = db.query(TrainingSession).order_by(TrainingSession.created_at.desc()).limit(limit).all()
        return [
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
                "steps_count": len(json.loads(row.steps_json or "[]")),
            }
            for row in rows
        ]
    finally:
        db.close()
