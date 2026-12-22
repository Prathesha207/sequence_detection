"""
inference_recording_service.py
===============================
Records exact ML-input raw video (`raw.<ext>`) and exact ML-annotated output
video (`annotated.<ext>`) plus `result.json` into one folder per sequence:

  <run_dir>/
    sequence_001_NORMAL/
      raw.<ext>        <- exact unannotated frames passed to ML
      annotated.<ext>  <- exact frames returned by ML draw_frame() + draw_final()
      result.json
    sequence_002_ANOMALY/
    sequence_003_ABORTED/
"""

import json
import logging
import os
import queue
import shutil
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional

import av
import cv2
import numpy as np

from app.core.app_paths import get_camera_inference_base_dir

logger = logging.getLogger("inference-recorder")


def _codec_config(recording_format: str) -> tuple[str, str, str, dict]:
    fmt = (recording_format or "MP4").upper()
    if fmt in ("MP4", "H264", "LIBX264"):
        return "libx264", "yuv420p", ".mp4", {"preset": "ultrafast", "crf": "18"}
    if fmt in ("MJPEG", "AVI"):
        return "mjpeg", "yuvj420p", ".avi", {}
    return "ffv1", "yuv420p", ".mkv", {"level": "3"}


def _open_av_writer(path: str, codec_name: str, pix_fmt: str, width: int, height: int, options: dict):
    """Open a PyAV VFR container (rate=1000 -> 1 ms PTS unit)."""
    try:
        container = av.open(path, mode="w")
        stream = container.add_stream(codec_name, rate=1000)
        stream.width = width
        stream.height = height
        stream.pix_fmt = pix_fmt
        if options:
            stream.options = dict(options)
        return container, stream
    except Exception as e:
        logger.error(f"[INFERENCE RECORDER] Failed to open {path}: {e}")
        return None, None


class InferenceRecorder:
    """Writes exact ML raw & annotated frames into one per-sequence folder."""

    def __init__(
        self,
        session_id: str,
        width: int,
        height: int,
        fps: int = 30,
        recording_format: str = "MP4",
        run_dir: Optional[str] = None,
        sequence_label: str = "sequence_001",
        record_raw: bool = True,
        record_processed: bool = True,
    ):
        self._width = int(width)
        self._height = int(height)
        self._fps = max(1, int(fps or 30))
        self._is_running = True
        self._start_mono: float = time.monotonic()
        self._last_pts_ms: int = -1
        self._last_raw: Optional[np.ndarray] = None
        self._last_proc: Optional[np.ndarray] = None
        self._sequence_label = sequence_label or "sequence_001"
        self.final_dir: Optional[str] = None

        now = datetime.now()
        if run_dir:
            self._run_dir = run_dir
        else:
            self._run_dir = os.path.join(
                str(get_camera_inference_base_dir(create=True)),
                now.strftime("%Y-%m-%d"),
                now.strftime("run_%H-%M-%S"),
            )

        self._pending_dir = os.path.join(self._run_dir, f"{self._sequence_label}_PENDING")
        os.makedirs(self._pending_dir, exist_ok=True)

        codec_name, pix_fmt, ext, options = _codec_config(recording_format)
        self._ext = ext

        self._raw_path = os.path.join(self._pending_dir, f"raw{ext}") if record_raw else None
        self._proc_path = os.path.join(self._pending_dir, f"annotated{ext}") if record_processed else None

        self._codec_name = codec_name
        self._pix_fmt = pix_fmt
        self._codec_options = options
        self._raw_container, self._raw_stream = (
            _open_av_writer(self._raw_path, codec_name, pix_fmt, self._width, self._height, options)
            if self._raw_path
            else (None, None)
        )
        # Opened lazily on the first annotated frame so ML sidebar width is preserved cleanly.
        self._proc_container, self._proc_stream = None, None

        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._thread = threading.Thread(
            target=self._worker,
            daemon=True,
            name=f"inf-rec-{self._sequence_label}-{session_id[:6]}",
        )
        self._thread.start()
        logger.info(
            f"[INFERENCE RECORDER] Started {self._sequence_label} -> {self._pending_dir} "
            f"(codec={codec_name}, {self._width}x{self._height})"
        )

    @staticmethod
    def _encode_frame(bgr: Optional[np.ndarray], stream, pts_ms: int) -> None:
        if bgr is None or stream is None:
            return
        if bgr.shape[1] != stream.width or bgr.shape[0] != stream.height:
            bgr = cv2.resize(bgr, (stream.width, stream.height))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format=stream.pix_fmt)
        frame.pts = pts_ms
        for pkt in stream.encode(frame):
            stream.container.mux(pkt)

    @staticmethod
    def _flush_and_close(stream, container) -> None:
        if stream and container:
            try:
                for pkt in stream.encode():
                    container.mux(pkt)
                container.close()
            except Exception as e:
                logger.error(f"[INFERENCE RECORDER] Container close error: {e}")

    def _worker(self) -> None:
        frames_written = 0
        try:
            while self._is_running or not self._queue.empty():
                try:
                    raw_bgr, proc_bgr, pts_ms = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                try:
                    self._encode_frame(raw_bgr, self._raw_stream, pts_ms)
                    if self._proc_path and self._proc_stream is None and proc_bgr is not None:
                        ann_h, ann_w = proc_bgr.shape[:2]
                        # libx264 / yuv420p require even width & height
                        ann_w = max(2, (ann_w // 2) * 2)
                        ann_h = max(2, (ann_h // 2) * 2)
                        self._proc_container, self._proc_stream = _open_av_writer(
                            self._proc_path,
                            self._codec_name,
                            self._pix_fmt,
                            ann_w,
                            ann_h,
                            self._codec_options,
                        )
                    self._encode_frame(proc_bgr, self._proc_stream, pts_ms)
                except Exception as e:
                    logger.warning(f"[INFERENCE RECORDER] Encode error: {e}")
                frames_written += 1
        except Exception as exc:
            logger.error(f"[INFERENCE RECORDER] Worker error: {exc}", exc_info=True)
        finally:
            self._flush_and_close(self._raw_stream, self._raw_container)
            self._flush_and_close(self._proc_stream, self._proc_container)
            logger.info(f"[INFERENCE RECORDER] Worker ended ({self._sequence_label}) — frames={frames_written}")

    def _enqueue(self, raw_bgr: Optional[np.ndarray], proc_bgr: Optional[np.ndarray], pts_ms: int) -> None:
        try:
            self._queue.put_nowait((raw_bgr, proc_bgr, pts_ms))
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait((raw_bgr, proc_bgr, pts_ms))
            except Exception:
                pass

    def write(
        self,
        raw_frame: np.ndarray,
        annotated_frame: Optional[np.ndarray] = None,
        pts_ms: Optional[int] = None,
    ) -> None:
        """Enqueue one exact ML raw frame + annotated frame pair with monotonic wall-clock PTS."""
        if not self._is_running or raw_frame is None:
            return
        if pts_ms is None:
            pts_ms = int((time.monotonic() - self._start_mono) * 1000)
        pts_ms = max(self._last_pts_ms + 1, int(pts_ms))
        self._last_pts_ms = pts_ms

        raw_copy = raw_frame.copy()
        ann_copy = (
            annotated_frame.copy()
            if isinstance(annotated_frame, np.ndarray)
            else raw_copy
        )
        self._last_raw = raw_copy
        self._last_proc = ann_copy
        self._enqueue(raw_copy, ann_copy, pts_ms)

    def append_card(self, card_frame: np.ndarray, duration_s: float = 2.0) -> None:
        """Append final verdict card to annotated video only (keeps raw video unannotated)."""
        if not self._is_running or card_frame is None or not self._proc_path:
            return
        step_ms = max(33, int(round(1000.0 / min(15, self._fps))))
        n_frames = max(1, int(round((duration_s * 1000.0) / step_ms)))
        card_copy = card_frame.copy()
        pts = max(self._last_pts_ms + 1, int((time.monotonic() - self._start_mono) * 1000))
        for _ in range(n_frames):
            self._last_pts_ms = pts
            self._last_proc = card_copy
            self._enqueue(None, card_copy, pts)
            pts += step_ms

    def _pad_and_stop(self) -> None:
        if self._last_raw is not None or self._last_proc is not None:
            pad_pts_ms = max(self._last_pts_ms + 1, int((time.monotonic() - self._start_mono) * 1000))
            self._last_pts_ms = pad_pts_ms
            self._enqueue(self._last_raw, self._last_proc, pad_pts_ms)
        self._is_running = False
        self._thread.join(timeout=30.0)
        if self._thread.is_alive():
            logger.warning("[INFERENCE RECORDER] Worker did not finish within 30s")

    def stop(self, final_status: str = "NORMAL", verdict: Optional[Dict[str, Any]] = None) -> str:
        """Flush, close containers, write result.json, and rename folder with final verdict status."""
        self._pad_and_stop()
        status_tag = (final_status or "NORMAL").strip().upper().replace(" ", "_")
        if verdict is not None:
            try:
                res_path = os.path.join(self._pending_dir, "result.json")
                with open(res_path, "w", encoding="utf-8") as f:
                    json.dump(verdict, f, indent=2, default=str)
            except Exception as e:
                logger.warning(f"[INFERENCE RECORDER] Failed to write result.json: {e}")

        target_dir = os.path.join(self._run_dir, f"{self._sequence_label}_{status_tag}")
        if os.path.exists(target_dir):
            target_dir = os.path.join(
                self._run_dir,
                f"{self._sequence_label}_{status_tag}_{int(time.time())}",
            )
        try:
            os.rename(self._pending_dir, target_dir)
            self.final_dir = target_dir
        except Exception as e:
            logger.error(f"[INFERENCE RECORDER] Failed to rename {self._pending_dir} -> {target_dir}: {e}")
            self.final_dir = self._pending_dir

        logger.info(f"[INFERENCE RECORDER] Saved {self._sequence_label} ({status_tag}) -> {self.final_dir}")
        return self.final_dir

    def discard(self) -> None:
        """Stop recording and delete the unfinished sequence folder."""
        self._pad_and_stop()
        try:
            shutil.rmtree(self._pending_dir, ignore_errors=True)
        except Exception as e:
            logger.error(f"[INFERENCE RECORDER] Failed discarding {self._pending_dir}: {e}")
