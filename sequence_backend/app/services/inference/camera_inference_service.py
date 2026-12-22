"""
camera_inference_service.py
===========================
Live, real-time per-frame SOP SEQUENCE inference (camera feeds, OAK streams, RTSP).
Uses `sequence_inference` (`start_cycle` -> `process` -> `draw` -> `stop_cycle`) directly
with wall-clock timestamps (`t=None`).
"""

import time
import threading
from typing import Dict, Any, Optional, Tuple

from app.ml import app_state
from app.ml import sequence_inference as seqinf
from app.core.logger import setup_logger

logger = setup_logger("camera-inference")

_SESSION_IDLE_TIMEOUT_SEC = 300

_sessions: Dict[str, Dict[str, Any]] = {}
_sessions_lock = threading.Lock()


def _get_or_create_session(
    session_id: str,
    original_filename: Optional[str],
    model_name: Optional[str],
    cycle_mode: Optional[bool] = None,
    save_results: Optional[bool] = None,
) -> Dict[str, Any]:
    with _sessions_lock:
        existing = _sessions.get(session_id)
        if existing is not None:
            stale_model = bool(model_name and existing.get("model_name") != model_name)
            if not existing.get("closed") and existing.get("final") is None and not stale_model:
                return existing
            _sessions.pop(session_id, None)
            try:
                if not existing.get("closed") and existing.get("mon") is not None:
                    seqinf.stop_cycle(session_id, existing["mon"])
            finally:
                if existing.get("inference_claimed"):
                    app_state.exit_inference("camera")

        if not app_state.try_enter_inference("camera"):
            active_kind = app_state.get_active_inference_kind()
            if app_state.get_mode() == "TRAINING":
                raise RuntimeError("Training is in progress -- camera inference cannot start")
            raise RuntimeError(f"GPU is currently in use by {active_kind or 'another process'} -- try again shortly")

        try:
            mon, active_model, steps = seqinf.start_cycle(
                session_id, model_name=model_name, cycle_mode=cycle_mode
            )
            if save_results is not None and hasattr(mon, "save_results"):
                mon.save_results = bool(save_results)
        except seqinf.SequenceBusyError as e:
            app_state.exit_inference("camera")
            raise RuntimeError(str(e))
        except Exception as e:
            logger.error(f"Failed to start camera inference session {session_id}: {e}", exc_info=True)
            app_state.exit_inference("camera")
            raise RuntimeError(str(e)) if isinstance(e, seqinf.SequenceInferenceError) else e

        session = {
            "mon": mon,
            "model_name": active_model,
            "steps": steps,
            "frames_processed": 0,
            "original_filename": original_filename,
            "last_active": time.time(),
            "t_origin": None,
            "inference_claimed": True,
            "inference_lock": threading.Lock(),
            "last_stats": None,
            "final": None,
            "closed": False,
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


def _control_stats(session_id: str, status: str, error: Optional[str] = None,
                   frames_processed: int = 0) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "session_id": session_id,
        "kind": "camera",
        "status": status,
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
    cycle_mode: Optional[bool] = None,
    draw_annotated: bool = True,
    save_results: Optional[bool] = None,
    **_kw,
) -> Tuple[Dict[str, Any], Any]:
    """Process one live BGR camera frame -> (stats, annotated_frame)."""
    if app_state.get_mode() == "TRAINING":
        return _control_stats(session_id, "PAUSED"), frame

    try:
        session = _get_or_create_session(
            session_id, video_name, model_name, cycle_mode=cycle_mode, save_results=save_results
        )
    except RuntimeError as e:
        logger.warning(f"Could not start camera session {session_id}: {e}")
        return _control_stats(session_id, "error", error=str(e)), frame

    if save_results is not None and session.get("mon") is not None and hasattr(session["mon"], "save_results"):
        session["mon"].save_results = bool(save_results)

    session["last_active"] = time.time()
    if session.get("final") is not None:
        return dict(session["last_stats"] or {}), frame

    try:
        with session["inference_lock"]:
            # Pass continuous monotonic session elapsed time instead of t=None so ML's
            # _cycle_restart() (_reset() -> replay ring timestamps) cannot reset _wall0
            # out from under replayed _t0 and clamp ts - _t0 to 0.0 (ZeroDivisionError).
            frame_t = t
            if frame_t is None:
                now_m = time.monotonic()
                if session.get("t_origin") is None:
                    session["t_origin"] = now_m
                frame_t = max(0.0, now_m - float(session["t_origin"]))
            res = seqinf.process(session["mon"], frame, t=frame_t)
    except Exception as e:
        logger.error(f"Error in sequence inference for session {session_id}: {e}", exc_info=True)
        return _control_stats(session_id, "error", error=str(e),
                              frames_processed=session["frames_processed"]), frame

    session["frames_processed"] = int(res.get("frame") or (session["frames_processed"] + 1))

    if draw_annotated:
        try:
            annotated_frame = seqinf.draw(frame, res)
        except Exception as draw_err:
            logger.warning(f"Sequence draw failed on camera frame {session['frames_processed']}: {draw_err}")
            annotated_frame = frame
    else:
        annotated_frame = frame

    H, W = frame.shape[:2]
    stats = dict(res)
    stats.update({
        "session_id": session_id,
        "kind": "camera",
        "original_filename": session.get("original_filename"),
        "steps": session["steps"],
        "video_width": W,
        "video_height": H,
        "model": stats.get("model") or session.get("model_name"),
    })
    session["last_stats"] = stats
    return stats, annotated_frame


def finish_session(session_id: str) -> Optional[Dict[str, Any]]:
    """Finalize the inspection cycle via stop_cycle() -> verdict, sequence, steps, anomalies."""
    session = _sessions.get(session_id)
    if not session:
        return None
    with session["inference_lock"]:
        if session.get("final") is None:
            verdict = seqinf.stop_cycle(session_id, session.get("mon"))
            session["closed"] = True
            base = dict(session.get("last_stats") or {
                "session_id": session_id,
                "filename": session.get("original_filename"),
                "kind": "camera",
                "model": session.get("model_name"),
                "steps": session.get("steps") or [],
            })
            base.update(verdict)
            base["final"] = True
            session["last_stats"] = base
            session["final"] = verdict
            if session.get("inference_claimed"):
                session["inference_claimed"] = False
                app_state.exit_inference("camera")
            logger.info(f"Camera session {session_id}: verdict {verdict.get('verdict')}  "
                        f"sequence {verdict.get('sequence')}")
    return session["last_stats"]


def reset_cycle_telemetry(session_id: str) -> None:
    """Reset per-cycle wrapper telemetry after ML 1.0.21 auto_next starts the next cycle."""
    session = _sessions.get(session_id)
    if not session:
        return
    with session["inference_lock"]:
        session["frames_processed"] = 0
        session["final"] = None
        session["last_stats"] = None
        session["last_active"] = time.time()


def render_annotated_frame(frame_bgr: Any, result: Optional[Dict[str, Any]]) -> Any:
    """Render ML HUD/box overlay onto frame_bgr on demand (used for preroll buffer on save)."""
    try:
        return seqinf.draw(frame_bgr, result)
    except Exception:
        return frame_bgr


def render_verdict_card(frame_bgr: Any, verdict: Optional[Dict[str, Any]]) -> Optional[Any]:
    """Render ML final verdict card overlay onto frame_bgr."""
    try:
        return seqinf.draw_final(frame_bgr, verdict)
    except Exception:
        return None


def get_session_status(session_id: str) -> Optional[Dict[str, Any]]:
    session = _sessions.get(session_id)
    if not session:
        return None
    stats = session.get("last_stats")
    if isinstance(stats, dict):
        return {k: v for k, v in stats.items() if not k.startswith("_")}
    return stats


def clear_session(session_id: str, discard_unfinished: bool = False) -> None:
    with _sessions_lock:
        session = _sessions.pop(session_id, None)
    if session:
        lock = session.get("inference_lock") or threading.Lock()
        try:
            with lock:
                if not session.get("closed") and session.get("mon") is not None:
                    seqinf.stop_cycle(session_id, session["mon"], discard=discard_unfinished)
                    session["closed"] = True
        finally:
            if session.pop("inference_claimed", False):
                app_state.exit_inference("camera")
        logger.info(f"Cleared camera session {session_id}")


def reset_session_for_next_video(session_id: str) -> None:
    clear_session(session_id)
