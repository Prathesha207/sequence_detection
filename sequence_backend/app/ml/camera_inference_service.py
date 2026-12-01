"""
camera_inference_service.py
===========================
Live, real-time per-frame SOP SEQUENCE inference (camera feeds, OAK streams, RTSP).
Delegates all ML work to `sequence_inference.py` (`sop_sequence 1.0.7` `run()`) so camera and video
streams return the exact same ML payload structure.
"""

import time
import threading
from typing import Dict, Any, Optional, Tuple

from app.ml import app_state
from app.core.logger import setup_logger

try:
    from app.ml import sequence_inference as seqinf
except ImportError:
    import sequence_inference as seqinf

logger = setup_logger("camera-inference")

_SESSION_IDLE_TIMEOUT_SEC = 300

_sessions: Dict[str, Dict[str, Any]] = {}
_sessions_lock = threading.Lock()


def _set_camera_engine(engine: Any) -> None:
    """Register an already-loaded SequenceEngine (shared automatically via seqinf.get_engine())."""
    if isinstance(engine, seqinf.SequenceEngine):
        seqinf.set_engine(engine)
        logger.info("[CAMERA] Shared SequenceEngine registered successfully.")


def _get_or_create_session(session_id: str, original_filename: Optional[str],
                           model_name: Optional[str]) -> Dict[str, Any]:
    with _sessions_lock:
        existing = _sessions.get(session_id)
        if existing is not None:
            seq_obj = existing.get("seq")
            stale_model = bool(model_name and existing.get("model_name") != model_name)
            if seq_obj is not None and existing.get("final") is None and not getattr(seq_obj, "closed", False) and not stale_model:
                return existing
            # Closed, finished, or switched model -> clear old session cleanly before opening a new one
            _sessions.pop(session_id, None)
            try:
                if seq_obj is not None and not getattr(seq_obj, "closed", False):
                    seq_obj.abort("replaced by new session")
            finally:
                if existing.get("inference_claimed"):
                    app_state.exit_inference("camera")

        if not app_state.try_enter_inference("camera"):
            active_kind = app_state.get_active_inference_kind()
            if app_state.get_mode() == "TRAINING":
                raise RuntimeError("Training is in progress -- camera inference cannot start")
            raise RuntimeError(f"GPU is currently in use by {active_kind or 'another process'} -- try again shortly")

        try:
            seq = seqinf.get_engine().open_session(
                session_id, kind="camera", source=original_filename, model_name=model_name
            )
        except seqinf.SequenceBusyError as e:
            app_state.exit_inference("camera")
            raise RuntimeError(str(e))
        except Exception as e:
            logger.error(f"Failed to start sequence inspection for camera session {session_id}: {e}", exc_info=True)
            app_state.exit_inference("camera")
            raise RuntimeError(str(e)) if isinstance(e, seqinf.SequenceInferenceError) else e

        session = {
            "seq": seq,
            "frames_processed": 0,
            "original_filename": original_filename,
            "model_name": seq.model_name,
            "last_active": time.time(),
            "inference_claimed": True,
            "inference_lock": threading.Lock(),
            "last_stats": None,
            "final": None,
        }
        _sessions[session_id] = session
        return session


def cleanup_stale_sessions(max_idle_seconds: int = _SESSION_IDLE_TIMEOUT_SEC) -> None:
    """Evict stale disconnected camera sessions."""
    now = time.time()
    stale = [sid for sid, s in list(_sessions.items()) if now - s.get("last_active", now) > max_idle_seconds]
    for sid in stale:
        logger.info(f"Evicting stale camera session {sid}")
        clear_session(sid)


def _control_stats(session_id: str, status: str, state: str, error: Optional[str] = None,
                   frames_processed: int = 0) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "session_id": session_id,
        "kind": "camera",
        "status": status,
        "state": state,
        "frame": frames_processed,
    }
    if error is not None:
        out["error"] = error
    return out


def run_inference(
    frame,
    session_id: str,
    video_name: Optional[str] = None,
    model_name: Optional[str] = None,
    t: Optional[float] = None,
    **_kw,
) -> Tuple[Dict[str, Any], Any]:
    """Process one live BGR camera frame through ML 1.0.7 run() -> (stats, annotated_frame)."""
    if app_state.get_mode() == "TRAINING":
        return _control_stats(session_id, "paused", "PAUSED"), frame

    try:
        session = _get_or_create_session(session_id, video_name, model_name)
    except RuntimeError as e:
        logger.warning(f"Could not start camera session {session_id}: {e}")
        return _control_stats(session_id, "error", "ERROR", error=str(e)), frame

    session["last_active"] = time.time()
    if session.get("final") is not None:
        return dict(session["last_stats"] or {}), frame

    seq = session["seq"]
    try:
        with session["inference_lock"]:
            fr = seq.process(frame, t=t)
    except Exception as e:
        logger.error(f"Error in sequence inference for session {session_id}: {e}", exc_info=True)
        return _control_stats(session_id, "error", "ERROR", error=str(e),
                              frames_processed=session["frames_processed"]), frame

    session["frames_processed"] = int(fr.stats.get("frame") or (session["frames_processed"] + 1))

    try:
        annotated_frame = seq.draw(frame, fr)
    except Exception as draw_err:
        logger.warning(f"Sequence draw failed on camera frame {session['frames_processed']}: {draw_err}")
        annotated_frame = frame

    H, W = frame.shape[:2]
    stats = dict(fr.stats)
    stats["session_id"] = session_id
    stats["original_filename"] = session.get("original_filename")
    stats["video_width"] = W
    stats["video_height"] = H
    if session.get("model_name"):
        stats["model"] = stats.get("model") or session["model_name"]
    session["last_stats"] = stats
    return stats, annotated_frame


def finish_session(session_id: str) -> Optional[Dict[str, Any]]:
    """Finalize the product cycle -> ML 1.0.7 verdict, sequence, steps, anomalies, and report."""
    session = _sessions.get(session_id)
    if not session:
        return None
    with session["inference_lock"]:
        if session.get("final") is None:
            final = session["seq"].finish()
            base = dict(session.get("last_stats") or {
                "session_id": session_id,
                "filename": session.get("original_filename"),
                "kind": "camera",
                "model": session.get("model_name"),
                "steps": session["seq"].steps,
            })
            session["last_stats"] = seqinf.merge_final(base, final)
            session["final"] = final
            if session.get("inference_claimed"):
                session["inference_claimed"] = False
                app_state.exit_inference("camera")
            logger.info(f"Camera session {session_id}: verdict {final.stats.get('verdict')}  "
                        f"sequence {final.stats.get('sequence')}")
    return session["last_stats"]


def get_session_status(session_id: str) -> Optional[Dict[str, Any]]:
    session = _sessions.get(session_id)
    if not session:
        return None
    stats = session.get("last_stats")
    if isinstance(stats, dict):
        return {k: v for k, v in stats.items() if not k.startswith("_")}
    return stats


def clear_session(session_id: str) -> None:
    with _sessions_lock:
        session = _sessions.pop(session_id, None)
    if session:
        try:
            seq = session.get("seq")
            if seq is not None and not seq.closed:
                seq.abort("session cleared")
        finally:
            if session.get("inference_claimed"):
                app_state.exit_inference("camera")
        logger.info(f"Cleared camera session {session_id}")


def reset_session_for_next_video(session_id: str) -> None:
    clear_session(session_id)
