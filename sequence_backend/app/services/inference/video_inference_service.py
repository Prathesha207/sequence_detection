"""
video_inference_service.py
==========================
Batch / offline video file SOP sequence inference (`sop_sequence 1.0.14`).
Decodes video frames, calls `sequence_inference` (`start_cycle` -> `process` ->
`draw` -> `stop_cycle` -> `draw_final`), writes annotated MP4 + final verdict card,
and pushes MJPEG preview frames + exact ML stats.
"""

import asyncio
import concurrent.futures
import copy
import json
import math
import os
import tempfile
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

import cv2

from app.core.logger import setup_logger
from app.ml import app_state
from app.ml import sequence_inference as seqinf

logger = setup_logger("video-inference")


class VideoInferenceService:
    def __init__(self):
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self._stats_lock = threading.RLock()
        self._gpu_lock = asyncio.Lock()
        self._ml_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def list_models(self):
        return seqinf.list_models()

    def model_info(self) -> Dict[str, Any]:
        return seqinf.loaded_info()

    def _signal_stream_end(self, session: Optional[Dict[str, Any]], target_queue: Optional[asyncio.Queue] = None):
        if not session and target_queue is None:
            return
        q = target_queue if target_queue is not None else session.get("queue")
        if q is None:
            return
        try:
            if q.full():
                try:
                    q.get_nowait()
                except (asyncio.QueueEmpty, ValueError):
                    pass
            q.put_nowait(None)
        except Exception:
            pass

    def stop_all_sessions(self):
        for session in list(self.sessions.values()):
            if not session["stop_event"].is_set():
                session["stop_event"].set()
            ml_stop = session.get("ml_stop_event")
            if ml_stop is not None:
                ml_stop.set()
            self._signal_stream_end(session)

    async def stop_other_sessions(self, exclude_session_id: Optional[str] = None, timeout: float = 2.5):
        other_ids = [sid for sid in list(self.sessions.keys()) if sid != exclude_session_id]
        for sid in other_ids:
            session = self.sessions.get(sid)
            if not session:
                continue
            if not session["stop_event"].is_set():
                session["stop_event"].set()
            ml_stop = session.get("ml_stop_event")
            if ml_stop is not None:
                ml_stop.set()
            self._signal_stream_end(session)

        start_wait = time.time()
        while (time.time() - start_wait) < timeout:
            if not any(self.sessions.get(sid, {}).get("is_task_active", False) for sid in other_ids):
                break
            await asyncio.sleep(0.01)

    def create_session(self, *args, original_filename: Optional[str] = None,
                       session_id: Optional[str] = None, model_name: Optional[str] = None, **_kw) -> str:
        if args:
            if isinstance(args[0], str) and not original_filename:
                original_filename = args[0]
            elif len(args) > 1 and isinstance(args[1], str) and not original_filename:
                original_filename = args[1]

        if app_state.get_mode() == "TRAINING":
            raise RuntimeError("Training is in progress -- please wait for it to finish before starting inference")
        if app_state.get_active_inference_kind() == "camera":
            raise RuntimeError("Live camera inference is currently active -- please stop it before starting a video upload")

        self.stop_all_sessions()

        session_id = session_id or str(uuid.uuid4())
        try:
            resolved = seqinf.resolve_model_name(model_name)
            steps = seqinf.model_steps(resolved)
        except Exception as e:
            logger.warning(f"Could not read model steps for session {session_id}: {e}")
            resolved, steps = model_name, []

        stats = {
            "session_id": session_id,
            "filename": original_filename,
            "kind": "video",
            "model": resolved,
            "steps": [{"step": s["step"], "label": s.get("label", ""), "kind": "waiting"} for s in steps],
            "steps_done": 0,
            "steps_total": len(steps),
            "order_done": [],
            "in_progress": [],
            "warnings": [],
            "sequence": [],
            "events": [],
            "detections": [],
            "status": "queued",
            "session_status": "queued",
            "ml_status": None,
            "status_color": None,
            "frame": 0,
            "frame_index": 0,
            "t": 0.0,
            "total_frames": 0,
            "progress": 0.0,
            "fps": 0.0,
            "latency_ms": {},
            "verdict": None,
            "anomalies": [],
            "final": False,
        }
        self.sessions[session_id] = {
            "status": "queued",
            "queue": asyncio.Queue(maxsize=2),
            "original_filename": original_filename,
            "model_name": model_name,
            "seq": None,
            "temp_files_to_cleanup": [],
            "stats": stats,
            "stop_event": asyncio.Event(),
            "run_seq": 0,
            "temp_file": None,
        }
        return session_id

    def get_status(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._stats_lock:
            session = self.sessions.get(session_id)
            return copy.deepcopy(session["stats"]) if session else None

    async def get_stream_generator(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session or session.get("cleanup_on_exit") or session["stop_event"].is_set():
            return

        if session.get("last_frame_bytes"):
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + session["last_frame_bytes"] +
                b"\r\n"
            )

        q = session["queue"]
        try:
            while True:
                if session.get("cleanup_on_exit") or session["stop_event"].is_set():
                    break
                try:
                    frame_bytes = await asyncio.wait_for(q.get(), timeout=0.35)
                except asyncio.TimeoutError:
                    continue
                if frame_bytes is None:
                    break
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame_bytes +
                    b"\r\n"
                )
        except asyncio.CancelledError:
            logger.info(f"Stream disconnected for session {session_id}")

    async def stop_session(self, session_id: str, timeout: float = 2.5):
        session = self.sessions.get(session_id)
        if session:
            session["stop_event"].set()
            ml_stop = session.get("ml_stop_event")
            if ml_stop is not None:
                ml_stop.set()
            session["status"] = "stopped"
            stats = session.get("stats")
            if isinstance(stats, dict):
                stats["status"] = "stopped"
                stats["session_status"] = "stopped"
                if session.get("cleanup_on_exit"):
                    stats["detections"] = []
                    stats["anomalies"] = []

            self._signal_stream_end(session)

            if not session.get("cleanup_on_exit"):
                last_bytes = session.get("last_frame_bytes")
                session_dir = session.get("session_dir")
                if last_bytes and session_dir and os.path.isdir(session_dir):
                    try:
                        with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as f:
                            f.write(last_bytes)
                    except Exception as e:
                        logger.warning(f"Could not write last_frame.jpg on stop_session: {e}")

            start_wait = time.time()
            while session.get("is_task_active", False) and (time.time() - start_wait < timeout):
                await asyncio.sleep(0.01)

    def _release_session_resources(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session:
            return
        session["last_frame_bytes"] = None
        if session.get("is_task_active", False):
            return
        self.clear_session_files(session_id)
        self.sessions.pop(session_id, None)

    async def clear_session(self, session_id: str, timeout: float = 3.0):
        session = self.sessions.get(session_id)
        if not session:
            return
        session["cleanup_on_exit"] = True
        await self.stop_session(session_id, timeout=timeout)
        self._release_session_resources(session_id)

    def clear_session_files(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session:
            return
        for tf in list(session.get("temp_files_to_cleanup", [])):
            try:
                if tf and os.path.exists(tf):
                    if "Desktop" in tf and "recordings" in tf:
                        continue
                    os.remove(tf)
                    logger.info(f"Cleaned up temporary upload file: {tf}")
            except Exception as e:
                logger.warning(f"Could not remove temporary file {tf}: {e}")
        session["temp_files_to_cleanup"] = []

    def start_run(self, session_id: str) -> int:
        session = self.sessions[session_id]
        session["run_seq"] += 1
        session["cleanup_on_exit"] = False
        session["stop_event"].set()
        old_ml_stop = session.get("ml_stop_event")
        if old_ml_stop is not None:
            old_ml_stop.set()
        old_queue = session["queue"]
        self._signal_stream_end(session, target_queue=old_queue)
        session["queue"] = asyncio.Queue(maxsize=2)
        session["stop_event"] = asyncio.Event()
        session["status"] = "processing"
        self._reset_session_stats(session_id)
        return session["run_seq"]

    def _is_current_run(self, session_id: str, run_seq: int) -> bool:
        session = self.sessions.get(session_id)
        return bool(session and session.get("run_seq") == run_seq)

    def _reset_session_stats(self, session_id: str):
        session = self.sessions.get(session_id)
        if not session:
            return
        old = session["stats"]
        steps = [{"step": r.get("step"), "label": r.get("label", ""), "kind": "waiting"}
                 for r in (old.get("steps") or [])]
        fresh = {
            "session_id": session_id,
            "filename": session.get("original_filename") or old.get("filename"),
            "original_filename": session.get("original_filename") or old.get("original_filename"),
            "kind": "video",
            "model": old.get("model"),
            "steps": steps,
            "steps_done": 0,
            "steps_total": len(steps),
            "order_done": [],
            "in_progress": [],
            "warnings": [],
            "sequence": [],
            "events": [],
            "detections": [],
            "status": "processing",
            "session_status": "processing",
            "ml_status": None,
            "status_color": None,
            "frame": 0,
            "frame_index": 0,
            "t": 0.0,
            "total_frames": old.get("total_frames", 0),
            "progress": 0.0,
            "fps": 0.0,
            "latency_ms": {},
            "verdict": None,
            "anomalies": [],
            "final": False,
        }
        with self._stats_lock:
            old.clear()
            old.update(fresh)

    async def process_video_task(self, session_id: str, temp_file_path: str,
                                 original_filename: Optional[str] = None,
                                 run_seq: Optional[int] = None):
        session = self.sessions.get(session_id)
        if not session or (run_seq is not None and not self._is_current_run(session_id, run_seq)):
            return

        if run_seq is None:
            run_seq = session.get("run_seq", 0)

        session["temp_file"] = temp_file_path
        if original_filename:
            session["original_filename"] = original_filename
            session["stats"]["original_filename"] = original_filename

        if not self._is_current_run(session_id, run_seq):
            return

        claimed_inference_lock = False
        session_dir = output_path = video_filename = results_json_path = None

        async with self._gpu_lock:
            if not self._is_current_run(session_id, run_seq):
                return
            if app_state.get_mode() == "TRAINING":
                session["status"] = "error"
                session["stats"]["status"] = "error"
                session["stats"]["session_status"] = "error"
                session["stats"]["error"] = "Training is in progress -- try again after it finishes"
                await self._cleanup_session(session_id)
                return

            if session["stop_event"].is_set():
                session["status"] = "stopped"
                session["stats"]["status"] = "stopped"
                session["stats"]["session_status"] = "stopped"
                await self._cleanup_session(session_id)
                return

            if not app_state.try_enter_inference("video"):
                session["status"] = "error"
                session["stats"]["status"] = "error"
                session["stats"]["session_status"] = "error"
                session["stats"]["error"] = (
                    "GPU is currently in use by another inference session (camera or training) -- try again shortly"
                )
                await self._cleanup_session(session_id)
                return
            claimed_inference_lock = True

            session["status"] = "processing"
            session["stats"]["status"] = "processing"
            session["stats"]["session_status"] = "processing"
            session["is_task_active"] = True

            logger.info(f"Starting inference for session {session_id}")

            cap = None
            out_writer = None
            out_size = None
            final = None
            last_annotated = None
            frame_idx = 0
            try:
                try:
                    from app.core.app_paths import get_ml_output_dir
                    base_output_dir = str(get_ml_output_dir())
                except Exception:
                    base_output_dir = os.path.join(tempfile.gettempdir(), "sequence_detection_output")
                session_dir = os.path.join(base_output_dir, session_id)
                os.makedirs(session_dir, exist_ok=True)
                session["session_dir"] = session_dir

                orig_name = original_filename or session.get("original_filename")
                if orig_name:
                    base_name = os.path.splitext(os.path.basename(orig_name))[0]
                    video_filename = f"{base_name}.mp4" if base_name.startswith("annotated_") else f"annotated_{base_name}.mp4"
                else:
                    video_filename = f"annotated_{session_id}.mp4"

                output_path = os.path.join(session_dir, video_filename)
                results_json_path = os.path.join(session_dir, "results.json")

                run_video_path = temp_file_path
                cap = cv2.VideoCapture(temp_file_path, cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    fallback_path = session.get("browser_video_path")
                    if fallback_path and fallback_path != temp_file_path:
                        cap.release()
                        cap = cv2.VideoCapture(fallback_path, cv2.CAP_FFMPEG)
                        if cap.isOpened():
                            run_video_path = fallback_path
                            logger.warning("OpenCV could not open raw upload; using browser transcode fallback")
                    if not cap.isOpened():
                        raise ValueError(f"Could not open video file: {temp_file_path}")

                raw_fps = cap.get(cv2.CAP_PROP_FPS)
                video_fps = float(raw_fps) if (raw_fps and math.isfinite(raw_fps) and raw_fps > 0) else 30.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total_frames <= 0:
                    cached_total = session.get("stats", {}).get("total_frames", 0)
                    if cached_total and cached_total > 0:
                        total_frames = cached_total
                    else:
                        try:
                            import imageio_ffmpeg
                            nframes, _ = imageio_ffmpeg.count_frames_and_secs(run_video_path)
                            if nframes and nframes > 0:
                                total_frames = int(nframes)
                        except Exception:
                            pass
                session["stats"]["total_frames"] = max(1, total_frames)

                loop = asyncio.get_running_loop()
                ml_stop_event = threading.Event()
                session["ml_stop_event"] = ml_stop_event
                if session["stop_event"].is_set() or not self._is_current_run(session_id, run_seq):
                    ml_stop_event.set()

                resolved_model = session.get("model_name")
                session["stats"]["output_dir"] = session_dir
                session["stats"]["results_json_path"] = results_json_path
                session["stats"]["output_file"] = output_path

                stream_annotated = bool(seqinf.get_config().stream_annotated)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                start_time = time.time()

                def _push_frame_bytes(fb: bytes) -> None:
                    if not self._is_current_run(session_id, run_seq):
                        return
                    try:
                        if session["queue"].full():
                            session["queue"].get_nowait()
                        session["queue"].put_nowait(fb)
                    except asyncio.QueueFull:
                        pass

                def _run_video_sync():
                    nonlocal cap, out_writer, last_annotated, frame_idx, total_frames
                    mon, _active_model, steps = seqinf.start_cycle(session_id, model_name=resolved_model)
                    initial_steps = [{"step": s["step"], "label": s.get("label", ""), "kind": "waiting"}
                                     for s in steps]
                    try:
                        idx = 0
                        while not ml_stop_event.is_set() and self._is_current_run(session_id, run_seq):
                            ok, frame_bgr = cap.read()
                            if not ok or frame_bgr is None:
                                break
                            res = seqinf.process(mon, frame_bgr, t=idx / video_fps)
                            ann_bgr = seqinf.draw(frame_bgr, res, boxes=True)
                            idx += 1

                            frame_idx = int(res.get("frame") or idx)
                            h_f, w_f = frame_bgr.shape[:2]
                            if frame_idx > total_frames:
                                total_frames = frame_idx

                            ann_h, ann_w = ann_bgr.shape[:2]
                            if out_writer is None:
                                out_size = (ann_w, ann_h)
                                out_writer = cv2.VideoWriter(output_path, fourcc, video_fps, out_size)
                            if (ann_w, ann_h) != out_size:
                                ann_bgr = cv2.resize(ann_bgr, out_size)
                            out_writer.write(ann_bgr)
                            last_annotated = ann_bgr

                            stream_img = ann_bgr if stream_annotated else frame_bgr
                            ok_enc, buf = cv2.imencode(".jpg", stream_img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                            if ok_enc:
                                fb = buf.tobytes()
                                session["last_frame_bytes"] = fb
                                if frame_idx % 30 == 1 and session_dir and os.path.isdir(session_dir):
                                    try:
                                        with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as lf:
                                            lf.write(fb)
                                    except Exception:
                                        pass
                                try:
                                    loop.call_soon_threadsafe(_push_frame_bytes, fb)
                                except RuntimeError:
                                    pass

                            elapsed = time.time() - start_time
                            progress = min(99.0, round((frame_idx / total_frames) * 100, 1)) if total_frames > 0 else 0.0

                            frame_stats = dict(res)
                            ml_frame_status = frame_stats.pop("status", None)
                            with self._stats_lock:
                                session["stats"].update(frame_stats)
                                session["stats"].update({
                                    "status": "processing",
                                    "session_status": "processing",
                                    "ml_status": ml_frame_status,
                                    "steps": initial_steps,
                                    "original_filename": session.get("original_filename"),
                                    "total_frames": max(total_frames, frame_idx),
                                    "frame": frame_idx,
                                    "progress": round(progress, 1),
                                    "video_width": w_f,
                                    "video_height": h_f,
                                    "output_dir": session_dir,
                                    "results_json_path": results_json_path,
                                    "output_file": output_path,
                                })

                            if frame_idx % 50 == 0:
                                logger.info(
                                    f"Session {session_id}: frame {frame_idx}/{total_frames} "
                                    f"({round(elapsed, 1)}s elapsed)"
                                )

                        verdict = seqinf.stop_cycle(session_id, mon)
                        card = None
                        if (
                            not ml_stop_event.is_set()
                            and self._is_current_run(session_id, run_seq)
                            and last_annotated is not None
                        ):
                            card = seqinf.draw_final(last_annotated, verdict)
                        return verdict, card
                    except Exception:
                        seqinf.stop_cycle(session_id, mon)
                        raise

                logger.info(f"Running sop_sequence 1.0.14 video loop for session {session_id} (fps={video_fps})")
                final, card = await loop.run_in_executor(self._ml_executor, _run_video_sync)

                current = self._is_current_run(session_id, run_seq)
                eof = current and not ml_stop_event.is_set() and not bool(final.get("stopped"))

                if eof and frame_idx > 0:
                    final_stats = dict(final)
                    final_stats.pop("status", None)
                    with self._stats_lock:
                        session["stats"].update(final_stats)
                        session["stats"]["ml_status"] = final_stats.get("verdict")
                        session["stats"]["final"] = True
                        session["stats"]["order_done"] = list(final_stats.get("sequence") or [])
                        session["stats"]["steps_done"] = len(session["stats"]["order_done"])
                        session["stats"]["steps_total"] = len(final_stats.get("steps") or session["stats"].get("steps") or [])
                    logger.info(
                        f"Session {session_id}: verdict {final_stats.get('verdict')} "
                        f"sequence {final_stats.get('sequence')}"
                    )

                    if out_writer and last_annotated is not None and card is not None:
                        try:
                            if card.shape[:2] != last_annotated.shape[:2]:
                                card = cv2.resize(card, (last_annotated.shape[1], last_annotated.shape[0]))
                            for _ in range(max(1, int(round(2 * video_fps)))):
                                out_writer.write(card)
                            if stream_annotated:
                                ok_, buf_ = cv2.imencode(".jpg", card, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                                if ok_:
                                    session["last_frame_bytes"] = buf_.tobytes()
                                    _push_frame_bytes(session["last_frame_bytes"])
                        except Exception as card_err:
                            logger.warning(f"Could not append the verdict card: {card_err}")

                with self._stats_lock:
                    if eof and current:
                        session["status"] = "completed"
                        session["stats"]["status"] = "completed"
                        session["stats"]["session_status"] = "completed"
                        session["stats"]["progress"] = 100.0
                        if frame_idx > 0:
                            session["stats"]["total_frames"] = frame_idx
                            session["stats"]["frame"] = frame_idx
                    elif (session["stop_event"].is_set() or bool(final and final.get("stopped"))) and current:
                        session["status"] = "stopped"
                        session["stats"]["status"] = "stopped"
                        session["stats"]["session_status"] = "stopped"
                    elif current:
                        session["status"] = "completed"
                        session["stats"]["status"] = "completed"
                        session["stats"]["session_status"] = "completed"
                        session["stats"]["progress"] = 100.0

                last_bytes = session.get("last_frame_bytes")
                if last_bytes and session_dir and os.path.isdir(session_dir):
                    try:
                        with open(os.path.join(session_dir, "last_frame.jpg"), "wb") as f:
                            f.write(last_bytes)
                    except Exception as e:
                        logger.warning(f"Could not persist last_frame.jpg for session {session_id}: {e}")

                with self._stats_lock:
                    stats_snapshot = copy.deepcopy(session["stats"])
                try:
                    with open(results_json_path, "w", encoding="utf-8") as f:
                        json.dump(stats_snapshot, f, indent=2, default=str)
                except Exception as e:
                    logger.warning(f"Could not write results.json for session {session_id}: {e}")

            except Exception as e:
                logger.error(f"Inference error in session {session_id}: {e}", exc_info=True)
                session["status"] = "error"
                session["stats"]["status"] = "error"
                session["stats"]["session_status"] = "error"
                cause = getattr(e, "__cause__", None)
                session["stats"]["error"] = f"{e} (Root cause: {cause})" if (cause and str(cause) not in str(e)) else str(e)
            finally:
                session["is_task_active"] = False
                session["ml_stop_event"] = None
                session["seq"] = None
                if out_writer:
                    out_writer.release()
                if cap:
                    cap.release()
                if claimed_inference_lock:
                    app_state.exit_inference("video")
                if self._is_current_run(session_id, run_seq):
                    await self._cleanup_session(session_id)
                if session.get("cleanup_on_exit"):
                    self._release_session_resources(session_id)
                logger.info(f"Finished inference for session {session_id} with status {session['status']}")

        if session.get("status") == "completed" and session_dir and not session.get("cleanup_on_exit"):
            self._archive_completed_session(
                session_id=session_id,
                session_dir=session_dir,
                output_path=output_path,
                video_filename=video_filename,
                results_json_path=results_json_path,
            )

    def _archive_completed_session(
        self,
        session_id: str,
        session_dir: str,
        output_path: str,
        video_filename: str,
        results_json_path: str,
    ):
        def _do_archive():
            try:
                import shutil
                from app.core.app_paths import get_offline_inference_base_dir

                inf_base = get_offline_inference_base_dir(create=True)
                today_str = datetime.now().strftime("%Y-%m-%d")
                archive_dir = os.path.join(str(inf_base), today_str, session_id)
                os.makedirs(archive_dir, exist_ok=True)

                if os.path.abspath(session_dir) != os.path.abspath(archive_dir):
                    if output_path and os.path.exists(output_path):
                        dest_video = os.path.join(archive_dir, video_filename)
                        shutil.copy2(output_path, dest_video)
                        session = self.sessions.get(session_id)
                        if session and "stats" in session:
                            session["stats"]["output_file"] = dest_video
                        logger.info(f"[ARCHIVE] Saved annotated video copy: {dest_video}")

                    if results_json_path and os.path.exists(results_json_path):
                        shutil.copy2(results_json_path, archive_dir)

                    last_frame_file = os.path.join(session_dir, "last_frame.jpg")
                    if os.path.exists(last_frame_file):
                        shutil.copy2(last_frame_file, archive_dir)
                else:
                    session = self.sessions.get(session_id)
                    if session and "stats" in session:
                        session["stats"]["output_file"] = output_path

                session = self.sessions.get(session_id)
                if session and "stats" in session:
                    session["stats"]["archived_results_dir"] = archive_dir
            except Exception as arch_err:
                logger.warning(f"[ARCHIVE] Could not finalize inference results: {arch_err}")

        self._io_executor.submit(_do_archive)

    async def _cleanup_session(self, session_id: str):
        session = self.sessions.get(session_id)
        if session:
            self._signal_stream_end(session)


video_inference_service = VideoInferenceService()
ml_inference_service = video_inference_service
