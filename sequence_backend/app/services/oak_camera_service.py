import asyncio
import ipaddress
import os
import re
import threading
import time
from collections import deque
from datetime import datetime
from queue import Queue, Empty, Full
from typing import Any

import cv2
import depthai as dai
import numpy as np
import logging
from app.services.realtime_log_service import realtime_log_service

logger = logging.getLogger("oak-camera")

# Sentinel placed between videos in folder mode (not the final EOF None)
_VIDEO_BOUNDARY = object()

# Guards dai.Device.getAllAvailableDevices() against concurrent XLink segfaults
_depthai_device_enum_lock = threading.Lock()


def _is_ip_address(val: str | None) -> bool:
    s = (val or "").strip()
    if not s:
        return False
    try:
        ipaddress.ip_address(s)
        return True
    except ValueError:
        return False


def _is_usb_port_path(val: str | None) -> bool:
    """Match USB topology strings like '1.5' or '2.1.3' (never valid IPv4/IPv6)."""
    s = (val or "").strip()
    if not s or _is_ip_address(s):
        return False
    return bool(re.fullmatch(r"\d+(?:\.\d+){1,2}", s))


def _extract_dai_device_id(obj: Any) -> str:
    """Extract unique DepthAI hardware ID (deviceId in DAI 3.x, mxid in DAI 2.x)."""
    if obj is None:
        return ""
    for attr in ("deviceId", "mxid"):
        val = str(getattr(obj, attr, "") or "").strip()
        if val:
            return val
    for fn_name in ("getDeviceId", "getMxId"):
        fn = getattr(obj, fn_name, None)
        if callable(fn):
            try:
                val = str(fn() or "").strip()
                if val:
                    return val
            except Exception:
                pass
    get_desc = getattr(obj, "getXLinkDeviceDesc", None)
    if callable(get_desc):
        try:
            desc = get_desc()
            for attr in ("mxid", "deviceId"):
                val = str(getattr(desc, attr, "") or "").strip()
                if val:
                    return val
        except Exception:
            pass
    return ""


def classify_dai_device(d: Any) -> tuple[bool, str, str, str]:
    """Return (is_usb, mxid, ip_or_id, display_name) for a DepthAI DeviceInfo."""
    mxid = _extract_dai_device_id(d)
    name = str(getattr(d, "name", "") or "").strip()
    protocol = str(getattr(d, "protocol", "") or "").strip()
    state = str(getattr(d, "state", "") or "").strip()
    desc_name = ""
    try:
        desc = d.getXLinkDeviceDesc()
        desc_name = str(getattr(desc, "name", "") or "").strip()
    except Exception:
        pass

    proto_upper = protocol.upper()
    if "TCP" in proto_upper or _is_ip_address(desc_name) or _is_ip_address(name) or desc_name.lower().endswith(".local") or name.lower().endswith(".local"):
        is_usb = False
    elif "USB" in proto_upper or "usb" in name.lower() or "usb" in state.lower():
        is_usb = True
    else:
        is_usb = not (_is_ip_address(desc_name) or _is_ip_address(name))

    if is_usb:
        ip_or_id = mxid or desc_name or name or "usb"
        if mxid:
            display_name = f"OAK USB ({mxid[:8]})"
        elif _is_usb_port_path(desc_name or name):
            display_name = f"OAK USB (Port {desc_name or name})"
        else:
            display_name = desc_name or name or "OAK USB Camera"
    else:
        ip_or_id = desc_name or name or mxid
        display_name = f"OAK PoE ({ip_or_id})" if ip_or_id else "OAK PoE Camera"
    return is_usb, mxid, ip_or_id, display_name



class OakCameraService:
    """Single OAK-D camera service for DHTX.

    Pipeline (2 DAI output nodes):
      Camera -> VideoEncoder (MJPEG) -> _mjpeg_dai_queue
      Camera -> raw NV12             -> _raw_dai_queue

    Capture threads (3):
      _mjpeg_thread   : drains MJPEG DAI queue -> pushes JPEG into asyncio stream_queue
      _hires_thread   : drains raw NV12 DAI queue -> puts NV12 packets into _hires_packet_queue
      _convert_thread : pulls NV12 packets -> getCvFrame() -> stores _latest_bgr

    Streaming:
      HTTP StreamingResponse reads from stream_queue (asyncio.Queue)
      MJPEG thread pushes via run_coroutine_threadsafe (drop-oldest on full)
    """

    def __init__(self):
        # ---- Device ----
        self.device: dai.Device | None = None
        self.is_connected: bool = False
        self._last_connection_error: str | None = None

        # ---- Pipeline ----
        self._pipeline: dai.Pipeline | None = None
        self._is_running: bool = False
        self._pipeline_lock = threading.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self._capture_lock = threading.Lock()

        # ---- DAI queues ----
        self._mjpeg_dai_queue: Any = None
        self._raw_dai_queue: Any = None
        self._control_queue: Any = None

        # ---- Inter-thread queue (hires capture -> preview/inference converter) ----
        self._hires_packet_queue: Queue = Queue(maxsize=16)
        # Dedicated lossless recording queue so slow encoding/disk work never
        # adds latency to live preview/inference, and preview never drops recording frames.
        self._record_packet_queue: Queue = Queue()

        # ---- Offline frame queue (synchronized, every frame processed once) ----
        self._offline_frame_queue: Queue = Queue(maxsize=32) 
        self._offline_frame_index: int = 0
        self._offline_total_frames: int = 1

        # ---- Stream queue (MJPEG thread -> HTTP streaming endpoint) ----
        self._stream_queue: asyncio.Queue | None = None
        self._stream_subscribers: set[asyncio.Queue] = set()
        self._server_loop: asyncio.AbstractEventLoop | None = None
        self._is_streaming: bool = False

        # ---- Capture threads ----
        self._mjpeg_thread: threading.Thread | None = None
        self._hires_thread: threading.Thread | None = None
        self._convert_thread: threading.Thread | None = None
        self._record_thread: threading.Thread | None = None

        self._mjpeg_stop = threading.Event()
        self._hires_stop = threading.Event()
        self._convert_stop = threading.Event()
        self._record_stop = threading.Event()

        # ---- Latest BGR & JPEG frame caches (GIL-safe single ref assign) ----
        self._latest_bgr: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None
        self._latest_bgr_seq: int = 0
        self._latest_raw_pkt: Any = None
        self._latest_raw_pkt_seq: int = 0
        self._adj_lut: np.ndarray | None = None
        self._pipeline_width: int = 1920
        self._pipeline_height: int = 1080

        # ---- Camera settings ----
        self._active_camera_id: int | None = None
        self._active_device_id: str | None = None
        self._active_connection_type: str | None = None
        self._active_identifier: str | None = None
        self.control_mode: str = "auto"
        self.current_brightness: int = 0
        self.current_contrast: int = 50
        self.current_fps: float = 0.0
        self._configured_fps: int = 30
        self._ae_limit_us: int | None = None  # None = manual/steady mode
        self.current_exposure_us: int = 16000  # Default 16ms steady shutter
        self.current_gain: int = 400           # Default ISO 400 steady gain
        self.current_focus: int = 120          # Default lens position (0-255)
        self.auto_exposure_enabled: bool = False
        self.auto_focus_enabled: bool = False

        # ---- Recording ----
        self._active_recording: Any = None  # RecordingSession instance when active
        self._completed_recordings: dict[str, dict] = {}
        self._recording_stop_lock = threading.Lock()

        # ---- Inference ----
        self._inference_thread: threading.Thread | None = None
        self._inference_watchdog_thread: threading.Thread | None = None
        self._inference_stop = threading.Event()
        self._inference_cleanup_event = threading.Event()
        self._inference_cleanup_event.set()
        self._inference_lifecycle_lock = threading.Lock()
        self._inference_run_id: int = 0
        self._inference_ws_active: bool = False
        self._inference_subscribers: set[asyncio.Queue] = set()
        self._inference_sub_lock = threading.Lock()
        self._inference_history: list[dict] = []
        self._inference_cycle_counts: dict | None = None
        self._inference_loop: asyncio.AbstractEventLoop | None = None
        self._inference_session_id: str | None = None
        self._inference_save_results: bool = True
        self._inference_continuous: bool = True

        # ---- Offline inference ----
        self._offline_thread: threading.Thread | None = None
        self._offline_stop = threading.Event()
        self._inference_offline: bool = False

        # ---- Offline multi-video tracking ----
        self._total_videos: int = 1
        self._current_video_idx: int = 0
        self._current_video_name: str = ""


        # GPU sampler — runs independently, never blocks inference
        self._gpu_usage: float = -1.0
        self._gpu_sampler_thread: threading.Thread | None = None
        self._gpu_sampler_stop = threading.Event()

    # ==================== Device ====================

    async def connect(self, ip: str, connection_type: str | None = None) -> bool:
        loop = asyncio.get_running_loop()
        self._last_connection_error = None
        for attempt in range(2):
            try:
                logger.info(f"[DEVICE] Connecting to {ip} (type={connection_type or 'auto'}, attempt {attempt + 1}/2)")
                device_info = await loop.run_in_executor(None, self._resolve_device_info, ip, connection_type)
                logger.info(f"[DEVICE] Resolved connection target: {device_info}")
                self.device = await loop.run_in_executor(None, dai.Device, device_info)
                self.device.setLogLevel(dai.LogLevel.WARN)
                self.device.setLogOutputLevel(dai.LogLevel.WARN)
                self.is_connected = True
                resolved_hw_id = _extract_dai_device_id(self.device) or _extract_dai_device_id(device_info)
                resolved_mode = (connection_type or "").strip().lower()
                if resolved_mode not in ("usb", "ip"):
                    resolved_mode = "ip" if (_is_ip_address(ip) or ip.lower().endswith(".local") or "TCP" in str(getattr(device_info, "protocol", "")).upper()) else "usb"
                self._active_device_id = resolved_hw_id or None
                self._active_connection_type = resolved_mode
                self._active_identifier = (ip or "").strip() or None

                try:
                    usb_speed = self.device.getUsbSpeed()
                    logger.info(f"[DEVICE] Connected link speed: {usb_speed}")
                    if usb_speed == dai.UsbSpeed.HIGH:
                        logger.warning(
                            "[DEVICE] ⚠️ Camera connected via USB 2.0 (HIGH speed: ~35-40 MB/s). "
                            "Uncompressed 1080p stream exceeds USB 2.0 bandwidth and will cause X_LINK_ERROR. "
                            "Please connect camera to a blue USB 3.0 port using a USB 3.0 SuperSpeed cable."
                        )
                        realtime_log_service.add_log(
                            "camera",
                            "WARN",
                            "OAK connected at USB 2.0 speed! Use a USB 3.0 port and cable for stability.",
                            "warning"
                        )
                except Exception as speed_err:
                    logger.debug(f"[DEVICE] Could not determine USB speed: {speed_err}")

                logger.info(f"[DEVICE] Connected to {ip}")
                realtime_log_service.add_log(
                    "camera",
                    "CAMERA",
                    f"Camera connected ({ip})",
                    "success"
                )
                self._last_connection_error = None
                return True
            except Exception as e:
                err_str = str(e)
                if "already used" in err_str.lower() or "in use" in err_str.lower():
                    clean_msg = "Device is already used by another application/process. Make sure to close all applications/processes using the device before starting a new one."
                    self._last_connection_error = clean_msg
                    if attempt == 0:
                        logger.warning(f"[DEVICE] Device is reported in use, waiting 1.5s to retry: {clean_msg}")
                        await asyncio.sleep(1.5)
                        continue
                    else:
                        logger.warning(f"[DEVICE] Connection failed: {clean_msg}")
                        realtime_log_service.add_log(
                            "camera",
                            "CAMERA",
                            clean_msg,
                            "error"
                        )
                        self.is_connected = False
                        return False

                logger.error(f"[DEVICE] Connection failed: {e}")
                realtime_log_service.add_log(
                    "camera",
                    "CAMERA",
                    f"DEVICE Connection failed ({ip}): {e}",
                    "error"
                )
                self.is_connected = False
                self._last_connection_error = err_str
                return False
        self._last_connection_error = self._last_connection_error or "Failed after retries"
        return False

    @staticmethod
    def _resolve_device_info(identifier: str, connection_type: str | None = None):
        """Strictly resolve a DB camera to its matching USB or IP DeviceInfo (no cross-fallback)."""
        value = (identifier or "").strip()
        mode = (connection_type or "").strip().lower()
        if mode not in ("usb", "ip"):
            mode = "ip" if (_is_ip_address(value) or value.lower().endswith(".local")) else "usb"

        with _depthai_device_enum_lock:
            available = dai.Device.getAllAvailableDevices()

        if mode == "ip":
            if not value or value.lower() in {"usb", "auto"}:
                raise RuntimeError("No IP address configured for IP camera")
            for device_info in available:
                is_usb, mxid, ip_or_id, _ = classify_dai_device(device_info)
                if is_usb:
                    continue
                device_id = str(getattr(device_info, "deviceId", "") or "").strip()
                name = str(getattr(device_info, "name", "") or "").strip()
                if value in {ip_or_id, name, mxid, device_id}:
                    return device_info
            # Allow direct TCP connection across subnets when broadcast discovery didn't see it
            if _is_ip_address(value) or "." in value or value.lower().endswith(".local"):
                return dai.DeviceInfo(value)
            raise RuntimeError(f"Configured IP camera '{value}' was not found on the network")

        # Strict USB resolution
        usb_devices = [d for d in available if classify_dai_device(d)[0]]
        if not usb_devices:
            raise RuntimeError("No USB OAK camera detected (check USB cable/port)")

        if value and value.lower() not in {"", "usb", "auto", "127.0.0.1", "localhost"}:
            for device_info in usb_devices:
                _, mxid, ip_or_id, _ = classify_dai_device(device_info)
                device_id = str(getattr(device_info, "deviceId", "") or "").strip()
                name = str(getattr(device_info, "name", "") or "").strip()
                desc_name = ""
                try:
                    desc_name = str(getattr(device_info.getXLinkDeviceDesc(), "name", "") or "").strip()
                except Exception:
                    pass
                if value in {device_id, mxid, ip_or_id, name, desc_name}:
                    return device_info
            raise RuntimeError(f"Configured USB camera '{value}' is not connected")

        return usb_devices[0]

    async def disconnect(self) -> None:
        try:
            if self.device is not None:
                await asyncio.to_thread(self.device.close)
                logger.info("[DEVICE] Disconnected")
                realtime_log_service.add_log(
                    "camera",
                    "CAMERA",
                    "Camera disconnected",
                    "success"
                )
        except Exception as e:
            logger.error(f"[DEVICE] Disconnect error: {e}")
            realtime_log_service.add_log(
                "camera",
                "CAMERA",
                "DEVICE Disconnect error",
                "error"
            )
        finally:
            self.device = None
            self.is_connected = False
            self._active_device_id = None
            self._active_connection_type = None
            self._active_identifier = None

    # ==================== Pipeline ====================

    def _build_pipeline(self, pipeline: dai.Pipeline, config) -> bool:
        try:
            logger.info("[PIPELINE] Building...")

            # --- Resolution / FPS (parsed first — needed by AE limit below) ---
            resolution = config.resolution or "1920x1080"
            try:
                sep = "x" if "x" in resolution else "*"
                width, height = map(int, resolution.split(sep))
            except Exception:
                logger.warning("[PIPELINE] Bad resolution — fallback 1920x1080")
                width, height = 1920, 1080
            self._pipeline_width = width
            self._pipeline_height = height
            fps = int(config.fps or 30)
            self._configured_fps = fps
            logger.info(f"[PIPELINE] {width}x{height} @ {fps}fps")

            # --- Control mode ---
            self._active_camera_id = getattr(config, "id", None)
            control_mode = (config.control_mode or "auto").lower()
            self.control_mode = control_mode

            cam: Any = None
            is_color_camera = False

            # Try DepthAI unified Camera node first
            try:
                cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
                init_ctrl = cam.initialControl
            except Exception as cam_err:
                err_str = str(cam_err)
                logger.warning(f"[PIPELINE] dai.node.Camera build failed: {err_str}")
                if "OAK4 has not been setup yet" in err_str or "setup.luxonis.com" in err_str:
                    logger.error(
                        "[PIPELINE] Connected camera is an OAK4 device that requires setup! "
                        "Complete setup via https://setup.luxonis.com/ or run 'oakctl device setup apply'."
                    )
                    realtime_log_service.add_log(
                        "camera",
                        "CAMERA",
                        "OAK4 camera requires setup: visit https://setup.luxonis.com or run oakctl",
                        "error"
                    )

                # Attempt ColorCamera fallback (for RVC2 / classic OAK-D / OAK-1 devices)
                try:
                    logger.info("[PIPELINE] Attempting dai.node.ColorCamera fallback...")
                    cam = pipeline.create(dai.node.ColorCamera)
                    cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
                    if hasattr(dai.ColorCameraProperties, "SensorResolution"):
                        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
                    cam.setFps(fps)
                    cam.setInterleaved(False)
                    cam.setVideoSize(width, height)
                    init_ctrl = cam.initialControl
                    is_color_camera = True
                    logger.info("[PIPELINE] ColorCamera node created successfully as fallback")
                except Exception as color_err:
                    logger.error(f"[PIPELINE] ColorCamera fallback also failed: {color_err}")
                    raise cam_err

            if control_mode == "auto":
                # For standard inspection stream: Do NOT run CONTINUOUS_VIDEO autofocus (causes focus hunting on moving objects).
                # Keep autofocus OFF and lock to calibrated standard focus (120) and standard exposure (16ms, 400 ISO)
                # so the image remains perfectly steady and never hunts or flickers when objects move.
                self._ae_limit_us = None
                self.current_exposure_us = 16000
                self.current_gain = 400
                self.current_focus = 120
                self.current_brightness = 0
                self.current_contrast = 50
                self.auto_exposure_enabled = False
                self.auto_focus_enabled = False
                init_ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.OFF)
                init_ctrl.setManualFocus(self.current_focus)
                init_ctrl.setManualExposure(self.current_exposure_us, self.current_gain)
                self._rebuild_adjustment_lut()
                logger.info("[PIPELINE] Auto mode: calibrated steady stream (Focus=120, Exp=16ms, Gain=400 ISO, continuous AF hunting disabled)")
            else:
                self._ae_limit_us = None
                raw_exp = config.exposure if config.exposure is not None else 16
                raw_gain = config.gain if config.gain is not None else 400
                raw_focus = config.focus if config.focus is not None else 120
                raw_brightness = config.brightness if config.brightness is not None else 0
                raw_contrast = config.contrast if config.contrast is not None else 50
                try:
                    exposure_us = self._normalize_exposure_us(raw_exp)
                    gain = max(100, min(1600, int(round(float(raw_gain)))))
                    focus = max(0, min(255, int(round(float(raw_focus)))))
                    brightness = max(-50, min(50, int(round(float(raw_brightness)))))
                    contrast = max(0, min(100, int(round(float(raw_contrast)))))
                except Exception:
                    logger.warning("[PIPELINE] Invalid manual values — using calibrated defaults")
                    exposure_us, gain, focus, brightness, contrast = 16000, 400, 120, 0, 50

                self.current_exposure_us = exposure_us
                self.current_gain = gain
                self.current_focus = focus
                self.current_brightness = brightness
                self.current_contrast = contrast
                self.auto_exposure_enabled = False
                self.auto_focus_enabled = False

                init_ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.OFF)
                init_ctrl.setManualExposure(self.current_exposure_us, self.current_gain)
                init_ctrl.setManualFocus(self.current_focus)
                self._rebuild_adjustment_lut()
                logger.info(
                    f"[PIPELINE] Manual (from DB): exp={self.current_exposure_us}µs ({self.current_exposure_us / 1000:.1f}ms), "
                    f"gain={self.current_gain}, focus={self.current_focus}, "
                    f"brightness={self.current_brightness}, contrast={self.current_contrast}"
                )

            is_usb2 = False
            if self.device is not None:
                try:
                    if self.device.getUsbSpeed() == dai.UsbSpeed.HIGH:
                        is_usb2 = True
                        logger.warning(
                            "[PIPELINE] ⚠️ Detected USB 2.0 connection. "
                            "Uncompressed 1080p @ 30fps requires ~93 MB/s which exceeds USB 2.0 bandwidth (~35 MB/s). "
                            "Throttling raw frame output rate to 10 FPS to prevent XLink communication buffer overflows. "
                            "Please connect camera to a blue USB 3.0 port with a SuperSpeed cable for full 30 FPS."
                        )
                except Exception:
                    pass

            raw_fps = min(fps, 10) if is_usb2 else fps

            encoder = pipeline.create(dai.node.VideoEncoder)
            encoder.setDefaultProfilePreset(fps, dai.VideoEncoderProperties.Profile.MJPEG)
            encoder.setQuality(95)

            if not is_color_camera:
                # --- Node 1: MJPEG encoder → stream preview ---
                mjpeg_out = cam.requestOutput(
                    (width, height), type=dai.ImgFrame.Type.NV12, fps=fps
                )
                mjpeg_out.link(encoder.input)
                self._mjpeg_dai_queue = encoder.bitstream.createOutputQueue(maxSize=4, blocking=False)
                logger.info("[PIPELINE] Node 1: MJPEG encoder ready")

                # --- Node 2: Raw NV12 → inference / recording ---
                # maxSize=30 (~1s buffer at 30fps) prevents DepthAI from silently dropping
                # raw frames during transient Python/GIL/OS pauses.
                raw_out = cam.requestOutput(
                    (width, height), type=dai.ImgFrame.Type.NV12, fps=raw_fps
                )
                self._raw_dai_queue = raw_out.createOutputQueue(maxSize=30, blocking=False)
                logger.info(f"[PIPELINE] Node 2: Raw NV12 ready (fps={raw_fps}, queue=30)")
            else:
                cam.video.link(encoder.input)
                self._mjpeg_dai_queue = encoder.bitstream.createOutputQueue(maxSize=4, blocking=False)
                self._raw_dai_queue = cam.video.createOutputQueue(maxSize=30, blocking=False)
                logger.info("[PIPELINE] ColorCamera outputs wired successfully")

            # --- Camera control input ---
            self._control_queue = cam.inputControl.createInputQueue(maxSize=4, blocking=False)

            logger.info("[PIPELINE] Build success")
            return True

        except Exception as e:
            logger.error(f"[PIPELINE] Build failed: {e}", exc_info=True)
            return False

    def _cleanup_pipeline(self) -> None:
        with self._pipeline_lock:
            if self._pipeline is None:
                return
            logger.info("[PIPELINE] Stopping...")
            try:
                self._pipeline.stop()
                self._pipeline.wait()
            except Exception as e:
                logger.error(f"[PIPELINE] Stop error: {e}")
            finally:
                self._pipeline = None
                self._is_running = False
                self._mjpeg_dai_queue = None
                self._raw_dai_queue = None
                self._control_queue = None
                self._latest_jpeg = None
                self._latest_bgr = None
                self._latest_raw_pkt = None
            logger.info("[PIPELINE] Cleaned up")

    def _on_device_lost(self, reason: str = "Device disconnected") -> None:
        """Central teardown when DepthAI device disconnects, XLink crashes, or queues close."""
        with self._pipeline_lock:
            if not self._is_running and not self.is_connected:
                return
            logger.warning(f"[DEVICE] Teardown triggered: {reason}")
            self._is_running = False
            self.is_connected = False
            self._is_streaming = False
            self._active_camera_id = None
            self._active_device_id = None
            self._active_connection_type = None
            self._active_identifier = None

            # Signal capture & inference loops to stop
            self._mjpeg_stop.set()
            self._hires_stop.set()
            self._convert_stop.set()
            self._record_stop.set()
            self._inference_stop.set()

            # Invalidate queues so callers know device is unavailable
            self._mjpeg_dai_queue = None
            self._raw_dai_queue = None
            self._control_queue = None
            self._pipeline = None
            self._latest_jpeg = None
            self._latest_bgr = None

            # Wake up any streaming client queues with None sentinel so generators exit cleanly (thread-safe)
            loop = self._server_loop
            for q in list(self._stream_subscribers):
                if loop is not None and not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(q.put_nowait, None)
                    except Exception:
                        pass
                else:
                    try:
                        q.put_nowait(None)
                    except Exception:
                        pass
            self._stream_subscribers.clear()
            self._stream_queue = None

            # Close device handle safely if not already closed
            if self.device is not None:
                try:
                    self.device.close()
                except Exception:
                    pass
                self.device = None

            realtime_log_service.add_log(
                "camera",
                "CAMERA",
                f"Camera device disconnected: {reason}",
                "error"
            )

    

    # ── New method: background GPU sampler ───────────────────────────────────────
    def _start_gpu_sampler(self) -> None:
        """Samples GPU every 2s in background — never blocks inference."""
        def _loop():
            import subprocess
            while not self._gpu_sampler_stop.is_set():
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits"],
                        timeout=1,
                    )
                    self._gpu_usage = float(out.decode().strip().split("\n")[0])
                except Exception:
                    self._gpu_usage = -1.0
                self._gpu_sampler_stop.wait(timeout=2.0)   # sleep 2s between polls

        self._gpu_sampler_stop.clear()
        self._gpu_sampler_thread = threading.Thread(
            target=_loop, name="gpu-sampler", daemon=True
        )
        self._gpu_sampler_thread.start()

    def _stop_gpu_sampler(self) -> None:
        self._gpu_sampler_stop.set()
        if self._gpu_sampler_thread and self._gpu_sampler_thread.is_alive():
            self._gpu_sampler_thread.join(timeout=3.0)
        self._gpu_sampler_thread = None


    # ==================== Capture Threads ====================

    def _start_capture_threads(self) -> bool:
        with self._capture_lock:
            if not self._is_running or not self.is_connected or self._mjpeg_dai_queue is None:
                logger.warning("[CAPTURE] Cannot start — pipeline or device queue not running")
                return False

            mjpeg_alive = self._mjpeg_thread and self._mjpeg_thread.is_alive()
            hires_alive = self._hires_thread and self._hires_thread.is_alive()
            convert_alive = self._convert_thread and self._convert_thread.is_alive()
            record_alive = self._record_thread and self._record_thread.is_alive()

            if not mjpeg_alive:
                self._mjpeg_stop.clear()
                self._mjpeg_thread = threading.Thread(
                    target=self._mjpeg_loop, name="oak-mjpeg", daemon=True
                )
                self._mjpeg_thread.start()
                logger.info("[CAPTURE] MJPEG thread started")

            if not hires_alive:
                self._hires_stop.clear()
                self._hires_thread = threading.Thread(
                    target=self._hires_loop, name="oak-hires", daemon=True
                )
                self._hires_thread.start()
                logger.info("[CAPTURE] Hi-res thread started")

            if not convert_alive:
                self._convert_stop.clear()
                self._convert_thread = threading.Thread(
                    target=self._convert_loop, name="oak-convert", daemon=True
                )
                self._convert_thread.start()
                logger.info("[CAPTURE] Converter thread started")

            if not record_alive:
                self._record_stop.clear()
                self._record_thread = threading.Thread(
                    target=self._record_convert_loop, name="oak-record-convert", daemon=True
                )
                self._record_thread.start()
                logger.info("[CAPTURE] Recording converter thread started")

            return True

    def _stop_capture_threads(self) -> None:
        with self._capture_lock:
            logger.info("[CAPTURE] Stopping threads...")

            # Signal all
            self._mjpeg_stop.set()
            self._hires_stop.set()
            self._convert_stop.set()
            self._record_stop.set()

            # Join consumers first so producers never block on full queues
            if self._convert_thread and self._convert_thread.is_alive():
                self._convert_thread.join(timeout=5.0)
            self._convert_thread = None

            if self._record_thread and self._record_thread.is_alive():
                self._record_thread.join(timeout=5.0)
            self._record_thread = None

            if self._mjpeg_thread and self._mjpeg_thread.is_alive():
                self._mjpeg_thread.join(timeout=3.0)
            self._mjpeg_thread = None

            if self._hires_thread and self._hires_thread.is_alive():
                self._hires_thread.join(timeout=3.0)
            self._hires_thread = None

            self._latest_bgr = None
            self._latest_jpeg = None
            self._drain_hires_packet_queue()
            while not self._record_packet_queue.empty():
                try:
                    self._record_packet_queue.get_nowait()
                except Empty:
                    break

            logger.info("[CAPTURE] Threads stopped")

    def _drain_hires_packet_queue(self) -> None:
        drained = 0
        while not self._hires_packet_queue.empty():
            try:
                self._hires_packet_queue.get_nowait()
                drained += 1
            except Empty:
                break
        if drained:
            logger.info(f"[CAPTURE] Drained {drained} stale hi-res packets")

    # ---- Thread 1: MJPEG consumer ----

    def _mjpeg_loop(self) -> None:
        """Drains MJPEG DAI queue and pushes JPEG bytes into the asyncio stream_queue."""
        logger.info("[MJPEG] Thread running")
        frames = 0
        frames_pushed = 0
        frames_dropped = 0
        last_log = time.time()
        last_frame_ts = time.time()

        try:
            while not self._mjpeg_stop.is_set():
                if self._mjpeg_dai_queue is None:
                    time.sleep(0.001)
                    continue

                pkt = self._mjpeg_dai_queue.tryGet()
                if pkt is None:
                    # Watchdog: only trigger if actively streaming to clients and stalled for 15.0s
                    has_subscribers = bool(self._stream_subscribers) or (self._stream_queue is not None)
                    if (
                        self._is_running
                        and self.is_connected
                        and self._is_streaming
                        and has_subscribers
                        and time.time() - last_frame_ts > 15.0
                    ):
                        logger.error("[MJPEG] Watchdog: No MJPEG frames from camera for 15.0s during active streaming — device connection frozen")
                        self._on_device_lost("No MJPEG frames from camera for 15.0s")
                        break
                    time.sleep(0.001)
                    continue

                last_frame_ts = time.time()
                try:
                    jpeg = pkt.getData().tobytes()
                except Exception as e:
                    logger.warning(f"[MJPEG] Frame extraction failed: {e}")
                    continue
                frames += 1
                # Push to all subscribed client queues thread-safely (skip when software LUT owns stream)
                has_subscribers = bool(self._stream_subscribers) or (self._stream_queue is not None)
                loop = self._server_loop
                if self._adj_lut is None:
                    self._latest_jpeg = jpeg
                    if has_subscribers and loop is not None and not loop.is_closed():
                        try:
                            loop.call_soon_threadsafe(self._push_sync, jpeg)
                            frames_pushed += 1
                        except RuntimeError:
                            pass
                        except Exception as push_err:
                            logger.debug(f"[MJPEG] Stream push error: {push_err}")
                    else:
                        frames_dropped += 1
                else:
                    frames_dropped += 1

                now = time.time()
                if now - last_log >= 5.0:
                    elapsed = now - last_log
                    sub_count = len(self._stream_subscribers)
                    fps_val = frames / max(elapsed, 0.001)
                    bitrate_mbps = (frames_pushed * len(jpeg) * 8) / (max(elapsed, 0.001) * 1_000_000)
                    logger.info(
                        f"[MJPEG] FPS: {fps_val:.1f} | "
                        f"bitrate: {bitrate_mbps:.1f} Mbps | "
                        f"pushed: {frames_pushed} | "
                        f"dropped (no client): {frames_dropped} | "
                        f"subscribers: {sub_count}"
                    )
                    realtime_log_service.add_log(
                        "stream",
                        "NETWORK",
                        f"Live Stream: {fps_val:.1f} FPS, {bitrate_mbps:.1f} Mbps",
                        "info"
                    )
                    frames = 0
                    frames_pushed = 0
                    frames_dropped = 0
                    last_log = now

        except Exception as e:
            err_msg = str(e)
            if "closed" in err_msg.lower() or "xlink" in err_msg.lower():
                logger.warning(f"[MJPEG] Device connection lost: {err_msg}")
            else:
                logger.error(f"[MJPEG] Thread error: {e}", exc_info=True)
            self._on_device_lost(f"MJPEG queue closed: {err_msg}")
            realtime_log_service.add_log(
                "stream",
                "NETWORK",
                "MJPEG Thread disconnected",
                "error"
            )
        finally:
            logger.info("[MJPEG] Thread ended")

    # ---- Thread 2: Hi-res capture ----

    @staticmethod
    def _extract_nv12_frame(pkt) -> tuple[np.ndarray, np.ndarray] | None:
        """Unpack NV12 Y and UV planes safely, honoring DepthAI stride/plane alignment."""
        try:
            if hasattr(pkt, "getType") and pkt.getType() != dai.ImgFrame.Type.NV12:
                return None
            w = int(pkt.getWidth())
            h = int(pkt.getHeight())
        except Exception:
            return None

        if w <= 0 or h <= 0 or (w & 1) or (h & 1):
            return None

        data = np.asarray(pkt.getData(), dtype=np.uint8).ravel()
        uv_h = h // 2

        stride = w
        plane_h = h
        uv_offset = 0
        try:
            s = int(pkt.getStride())
            if s >= w:
                stride = s
        except Exception:
            pass
        try:
            ph = int(pkt.getPlaneHeight())
            if ph >= h:
                plane_h = ph
        except Exception:
            pass
        try:
            uv_offset = int(pkt.getPlaneStride(0))
        except Exception:
            uv_offset = 0

        if uv_offset >= h * stride and uv_offset + uv_h * stride <= data.size:
            y_plane = data[:plane_h * stride].reshape(plane_h, stride)[:h, :w].copy()
            uv_plane = data[uv_offset:uv_offset + uv_h * stride].reshape(uv_h, stride)[:, :w].copy()
            return y_plane, uv_plane

        total_rows = h + uv_h
        if data.size < total_rows * w:
            return None

        eff_stride = data.size // total_rows if (data.size % total_rows == 0) else w
        if eff_stride < w or total_rows * eff_stride > data.size:
            return None

        buf2d = data[:total_rows * eff_stride].reshape(total_rows, eff_stride)
        return buf2d[:h, :w].copy(), buf2d[h:total_rows, :w].copy()

    def _feed_lossless_recording(self, rec, pkt, cam_ts_sec: float | None, seq_num: int | None) -> bool:
        """Feed raw NV12 planes directly into FFV1 recording. Returns False to fall back to BGR."""
        extracted = self._extract_nv12_frame(pkt)
        if extracted is None:
            return False
        y_plane, uv_plane = extracted
        if y_plane.shape != (rec.height, rec.width):
            return False
        rec.add_nv12_frame(y_plane, uv_plane, cam_ts_sec=cam_ts_sec, seq_num=seq_num)
        return True

    def _hires_loop(self) -> None:
        """Drains raw NV12 DAI queue.
        - Routes EVERY captured packet to _record_packet_queue while recording is active (zero drops).
        - Keeps only the newest packet in _hires_packet_queue for low-latency preview/inference.
        """
        logger.info("[HIRES] Thread running")

        try:
            while not self._hires_stop.is_set():
                if self._raw_dai_queue is None:
                    time.sleep(0.001)
                    continue

                pkt = self._raw_dai_queue.tryGet()
                if pkt is None:
                    time.sleep(0.002)
                    continue

                # Preserve every raw packet for active recording on its dedicated worker
                rec = self._active_recording
                if rec is not None and getattr(rec, "is_running", False):
                    try:
                        rec._capture_packets_pending = getattr(rec, "_capture_packets_pending", 0) + 1
                        self._record_packet_queue.put_nowait((rec, pkt))
                    except Exception:
                        rec._capture_packets_pending = max(0, getattr(rec, "_capture_packets_pending", 1) - 1)
                        logger.exception("[RECORD] Could not queue captured camera packet")

                # Preview / inference queue always keeps only the newest packet for minimal latency
                self._latest_raw_pkt = pkt
                self._latest_raw_pkt_seq += 1

                if not (self._inference_ws_active and not self._inference_offline):
                    while not self._hires_packet_queue.empty():
                        try:
                            self._hires_packet_queue.get_nowait()
                        except Empty:
                            break
                    try:
                        self._hires_packet_queue.put_nowait(pkt)
                    except Full:
                        pass

        except Exception as e:
            err_msg = str(e)
            if "closed" in err_msg.lower() or "xlink" in err_msg.lower():
                logger.warning(f"[HIRES] Device connection lost: {err_msg}")
            else:
                logger.error(f"[HIRES] Thread error: {e}", exc_info=True)
            self._on_device_lost(f"Hi-res queue closed: {err_msg}")
        finally:
            logger.info("[HIRES] Thread ended")

    # ---- Thread 3: Converter (preview / inference — always newest frame) ----

    def _rebuild_adjustment_lut(self) -> None:
        """Build 256-entry uint8 LUT for Brightness (-50..+50 -> -100..+100) and Contrast (0..100, neutral=50).
        Clamps cleanly to [0, 255] without cv2.convertScaleAbs dark-pixel inversion and works on OAK-4 RVC4
        where hardware CameraControl.setBrightness()/setContrast() are unsupported.
        """
        if self.control_mode != "manual":
            self._adj_lut = None
            return
        b = int(self.current_brightness)
        c = int(self.current_contrast)
        if b == 0 and c in (0, 50):
            self._adj_lut = None
            return
        alpha = (c / 50.0) if c > 0 else 1.0
        beta = float(b) * 2.0
        x = np.arange(256, dtype=np.float32)
        self._adj_lut = np.clip((x - 128.0) * alpha + 128.0 + beta, 0, 255).astype(np.uint8)

    def _apply_lut(self, bgr: np.ndarray | None) -> np.ndarray | None:
        lut = self._adj_lut
        if bgr is None or lut is None:
            return bgr
        return cv2.LUT(bgr, lut)

    def _packet_to_bgr(self, pkt) -> np.ndarray | None:
        """Decode one NV12 DepthAI packet to BGR and apply clamped LUT brightness/contrast if active."""
        if pkt is None:
            return None
        return self._apply_lut(pkt.getCvFrame())

    def set_inference_save_results(self, enabled: bool) -> None:
        """Update live camera inference saving toggle immediately (even mid-run)."""
        self._inference_save_results = bool(enabled)
        logger.info(f"[INFERENCE] Live camera save_results updated -> {self._inference_save_results}")

    def _convert_loop(self) -> None:
        """Pulls the newest NV12 packet, converts to BGR (getCvFrame), stores latest for idle snapshots.
        When live camera inference owns the stream, conversion runs on-demand inside _inference_worker
        so CPU is not burned converting 20+ unused 1080p frames every second."""
        logger.info("[CONVERT] Thread running")
        frames = 0
        last_log = time.time()
        _first_frame_logged = False

        try:
            while not self._convert_stop.is_set() or not self._hires_packet_queue.empty():
                if self._inference_ws_active and not self._inference_offline:
                    self._drain_hires_packet_queue()
                    time.sleep(0.02)
                    continue

                # Drain to the newest available packet so preview/snapshots never lag behind
                pkt = None
                while not self._hires_packet_queue.empty():
                    try:
                        pkt = self._hires_packet_queue.get_nowait()
                    except Empty:
                        break
                if pkt is None:
                    try:
                        pkt = self._hires_packet_queue.get(timeout=0.05)
                    except Empty:
                        continue

                try:
                    display_bgr = self._packet_to_bgr(pkt)
                    if display_bgr is None:
                        continue
                except Exception as e:
                    logger.warning(f"[CONVERT] getCvFrame failed: {e}")
                    continue

                if not _first_frame_logged:
                    logger.info(f"[CONVERT] First frame received — shape={display_bgr.shape} | ae_limit_us={self._ae_limit_us} | configured_fps={self._configured_fps}")
                    _first_frame_logged = True

                self._latest_bgr = display_bgr  # GIL-safe single reference assignment
                self._latest_bgr_seq += 1

                # When software LUT brightness/contrast is active during idle preview, push adjusted MJPEG frames
                if self._adj_lut is not None:
                    has_subscribers = bool(self._stream_subscribers) or (self._stream_queue is not None)
                    loop = self._server_loop
                    if has_subscribers and loop is not None and not loop.is_closed():
                        ok_j, buf_j = cv2.imencode(".jpg", display_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok_j:
                            jpeg_lut = buf_j.tobytes()
                            self._latest_jpeg = jpeg_lut
                            try:
                                loop.call_soon_threadsafe(self._push_sync, jpeg_lut)
                            except Exception:
                                pass

                frames += 1
                now = time.time()
                if now - last_log >= 2.0:
                    elapsed = now - last_log
                    self.current_fps = round(frames / elapsed, 1) if elapsed > 0 else 0.0
                    logger.debug(f"[CONVERT] FPS: {self.current_fps} | recording: {self._active_recording is not None}")
                    frames = 0
                    last_log = now

        except Exception as e:
            logger.error(f"[CONVERT] Thread error: {e}", exc_info=True)
        finally:
            logger.info("[CONVERT] Thread ended")

    # ---- Thread 4: Dedicated Recording Converter (lossless, isolated from preview) ----

    def _record_convert_loop(self) -> None:
        """Converts queued recording packets independently without blocking live preview/inference."""
        logger.info("[RECORD-CONVERT] Thread running")
        try:
            while not self._record_stop.is_set() or not self._record_packet_queue.empty():
                try:
                    rec, pkt = self._record_packet_queue.get(timeout=0.05)
                except Empty:
                    continue

                try:
                    if not getattr(rec, "is_running", False):
                        continue

                    cam_ts_sec = None
                    seq_num = None
                    try:
                        ts = pkt.getTimestamp()
                        cam_ts_sec = ts.total_seconds() if hasattr(ts, "total_seconds") else float(ts)
                    except Exception:
                        pass
                    try:
                        seq_num = int(pkt.getSequenceNum())
                    except Exception:
                        pass

                    # Fast path: feed raw sensor NV12 planes directly into FFV1 unless LUT adjustment is active
                    if getattr(rec, "is_raw_nv12", False) and self._adj_lut is None:
                        if self._feed_lossless_recording(rec, pkt, cam_ts_sec=cam_ts_sec, seq_num=seq_num):
                            continue

                    frame = self._apply_lut(pkt.getCvFrame())

                    rec.add_frame(frame, cam_ts_sec=cam_ts_sec, seq_num=seq_num, copy_frame=False)
                except Exception as e:
                    logger.warning(f"[RECORD-CONVERT] Packet conversion failed: {e}")
                finally:
                    rec._capture_packets_pending = max(0, getattr(rec, "_capture_packets_pending", 1) - 1)
        except Exception as e:
            logger.error(f"[RECORD-CONVERT] Thread error: {e}", exc_info=True)
        finally:
            logger.info("[RECORD-CONVERT] Thread ended")

    # ==================== Stream Queue ====================

    def _push_sync(self, jpeg: bytes) -> None:
        """Runs on the asyncio event loop thread — drop-oldest push into all client queues.
        Invoked via loop.call_soon_threadsafe so no Futures/Tasks are created.
        """
        for q in list(self._stream_subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(jpeg)
            except asyncio.QueueFull:
                pass
        if self._stream_queue is not None and self._stream_queue not in self._stream_subscribers:
            if self._stream_queue.full():
                try:
                    self._stream_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._stream_queue.put_nowait(jpeg)
            except asyncio.QueueFull:
                pass

    async def _async_stream_push(self, jpeg: bytes) -> None:
        """Async fallback for pushing into client queues."""
        self._push_sync(jpeg)

    def subscribe_stream(self) -> asyncio.Queue:
        try:
            self._server_loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        q: asyncio.Queue = asyncio.Queue(maxsize=2)
        self._stream_subscribers.add(q)
        self._stream_queue = q
        logger.info(f"[STREAM] Client subscribed — active subscribers: {len(self._stream_subscribers)}")
        return q

    def unsubscribe_stream(self, q: asyncio.Queue | None = None) -> None:
        if q is not None:
            self._stream_subscribers.discard(q)
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
        else:
            for sub in list(self._stream_subscribers):
                while not sub.empty():
                    try:
                        sub.get_nowait()
                    except asyncio.QueueEmpty:
                        break
            self._stream_subscribers.clear()

        # Bugfix: Point _stream_queue to an existing active subscriber, not a dead queue!
        if self._stream_subscribers:
            self._stream_queue = next(iter(self._stream_subscribers))
        else:
            self._stream_queue = None
        logger.info(f"[STREAM] Client unsubscribed — remaining subscribers: {len(self._stream_subscribers)}")

    def _open_stream_queue(self) -> asyncio.Queue:
        return self.subscribe_stream()

    def _close_stream_queue(self, q: asyncio.Queue | None = None) -> None:
        self.unsubscribe_stream(q)

    async def get_stream_frame(self, timeout: float = 1.0) -> bytes | None:
        if self._latest_jpeg is not None:
            return self._latest_jpeg
        if self._stream_queue is not None:
            try:
                return await asyncio.wait_for(self._stream_queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        if self._latest_bgr is not None:
            try:
                frame_copy = self._latest_bgr.copy()
                loop = asyncio.get_running_loop()
                def _encode():
                    ret, buf = cv2.imencode(".jpg", frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    return buf.tobytes() if ret else None
                return await loop.run_in_executor(None, _encode)
            except Exception:
                pass
        return None

    # ==================== Frame Access ====================

    def get_bgr_frame(self) -> np.ndarray | None:
        """Latest BGR frame for inference / recording."""
        frame = self._latest_bgr
        return frame.copy() if frame is not None else None

    # ==================== Camera Controls ====================

    @property
    def is_running(self) -> bool:
        return self._is_running

    def is_recording_active(self) -> bool:
        return bool(self._active_recording is not None and getattr(self._active_recording, "is_running", False))

    def _normalize_exposure_us(self, exposure_val: float | int) -> int:
        """Normalize exposure value: <= 1000 is treated as milliseconds, > 1000 as microseconds."""
        val = float(exposure_val)
        exp_us = int(round(val * 1000.0)) if val <= 1000.0 else int(round(val))
        max_period_us = max(1000, int(1_000_000 / max(self._configured_fps, 1)))
        return max(100, min(max_period_us, exp_us))

    def _load_controls_from_config(self, config) -> None:
        """Hydrate runtime control state from the DB camera row BEFORE connecting hardware."""
        if config is None:
            return
        self._active_camera_id = getattr(config, "id", None)
        fps = int(getattr(config, "fps", None) or 30)
        self._configured_fps = fps
        control_mode = (getattr(config, "control_mode", None) or "auto").lower()
        if control_mode not in ("auto", "manual"):
            control_mode = "auto"
        self.control_mode = control_mode
        self._ae_limit_us = None
        self.auto_exposure_enabled = False
        self.auto_focus_enabled = False

        if control_mode == "auto":
            self.current_exposure_us = 16000
            self.current_gain = 400
            self.current_focus = 120
            self.current_brightness = 0
            self.current_contrast = 50
            self._rebuild_adjustment_lut()
            return

        raw_exp = getattr(config, "exposure", None)
        raw_gain = getattr(config, "gain", None)
        raw_focus = getattr(config, "focus", None)
        raw_brightness = getattr(config, "brightness", None)
        raw_contrast = getattr(config, "contrast", None)

        self.current_exposure_us = self._normalize_exposure_us(raw_exp if raw_exp is not None else 16)
        self.current_gain = max(100, min(1600, int(round(float(raw_gain if raw_gain is not None else 400)))))
        self.current_focus = max(0, min(255, int(round(float(raw_focus if raw_focus is not None and raw_focus >= 0 else 120)))))
        self.current_brightness = max(-50, min(50, int(round(float(raw_brightness if raw_brightness is not None else 0)))))
        self.current_contrast = max(0, min(100, int(round(float(raw_contrast if raw_contrast is not None else 50)))))
        self._rebuild_adjustment_lut()

    def get_current_controls(self) -> dict:
        return {
            "camera_id": self._active_camera_id,
            "control_mode": self.control_mode,
            "exposure": round(self.current_exposure_us / 1000.0, 2),
            "exposure_us": int(self.current_exposure_us),
            "gain": int(self.current_gain),
            "focus": int(self.current_focus),
            "brightness": int(self.current_brightness),
            "contrast": int(self.current_contrast),
            "auto_exposure": bool(self.auto_exposure_enabled),
            "auto_focus": bool(self.auto_focus_enabled),
            "locked_for_recording": self.is_recording_active(),
        }

    def _apply_current_controls_to_hardware(self, lock_awb: bool | None = None) -> None:
        """Re-apply the active saved/runtime controls via _control_queue so firmware never overrides them."""
        if not self._is_running or not self.is_connected or self._control_queue is None:
            return
        try:
            ctrl = dai.CameraControl()
            ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.OFF)
            ctrl.setManualFocus(self.current_focus)
            try:
                ctrl.setAutoExposureLock(False)
            except Exception:
                pass
            ctrl.setManualExposure(self.current_exposure_us, self.current_gain)
            self._rebuild_adjustment_lut()

            if lock_awb is not None:
                try:
                    ctrl.setAutoWhiteBalanceLock(bool(lock_awb))
                except Exception:
                    pass

            self._control_queue.send(ctrl)
            logger.info(
                f"[CONTROL] Applied runtime controls -> mode={self.control_mode}, "
                f"exp={self.current_exposure_us}µs ({self.current_exposure_us / 1000:.1f}ms), "
                f"gain={self.current_gain} ISO, focus={self.current_focus}, "
                f"brightness={self.current_brightness}, contrast={self.current_contrast}"
                + (f", awb_lock={lock_awb}" if lock_awb is not None else "")
            )
        except Exception as e:
            if "closed" in str(e).lower() or "xlink" in str(e).lower():
                self._on_device_lost("Control queue closed during control sync")
            else:
                logger.warning(f"[CONTROL] Runtime control apply failed: {e}")

    def reset_controls(self) -> dict:
        """Resets camera controls to active database configuration or calibrated steady stream defaults.
        Disables continuous AF hunting and AE fluctuations so object movement does not cause blur or flicker.
        """
        if self.is_recording_active():
            logger.warning("[CONTROL] Rejected reset_controls — recording is active")
            return {
                "status": "error",
                "locked": True,
                "message": "Camera controls are locked while recording is active",
                "settings": self.get_current_controls(),
            }

        from app.core.database import SessionLocal
        from app.models.camera_model import Camera
        from app.services import camera_service

        db = SessionLocal()
        cam = None
        try:
            if self._active_camera_id is not None:
                cam = db.query(Camera).filter(Camera.id == self._active_camera_id).first()
            if cam is None:
                cam = camera_service.get_camera_config(db)
            if cam is not None:
                self.current_brightness = cam.brightness if cam.brightness is not None else 0
                self.current_contrast = cam.contrast if cam.contrast is not None else 50
                self.current_gain = int(cam.gain) if cam.gain is not None else 400
                self.current_focus = int(cam.focus) if cam.focus is not None and cam.focus >= 0 else 120
                exp_ms = float(cam.exposure) if cam.exposure is not None else 16.0
                self.current_exposure_us = self._normalize_exposure_us(exp_ms)
                self.auto_exposure_enabled = bool(cam.auto_exposure)
                self.auto_focus_enabled = bool(cam.auto_focus)
                self.control_mode = cam.control_mode or "manual"
            else:
                self.current_brightness = 0
                self.current_contrast = 50
                self.current_gain = 400
                self.current_focus = 120
                self.current_exposure_us = 16000
                self.auto_exposure_enabled = False
                self.auto_focus_enabled = False
                self.control_mode = "manual"
        finally:
            db.close()

        self._rebuild_adjustment_lut()

        if not self._is_running or not self.is_connected or self._control_queue is None:
            return {
                "status": "ok",
                "message": "Controls reset to saved database settings",
                "settings": self.get_current_controls(),
            }

        ctrl = dai.CameraControl()
        try:
            ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.OFF)
            ctrl.setManualFocus(self.current_focus)
            ctrl.setManualExposure(self.current_exposure_us, self.current_gain)
            try:
                ctrl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
                ctrl.setAutoWhiteBalanceLock(False)
            except Exception:
                pass

            self._control_queue.send(ctrl)
            logger.info(f"[CONTROL] 🔄 Camera reset to saved database settings (Focus={self.current_focus}, Exp={self.current_exposure_us}µs, Gain={self.current_gain})")
            return {
                "status": "ok",
                "message": "Camera controls reset to saved database settings",
                "settings": self.get_current_controls(),
            }
        except Exception as e:
            logger.warning(f"[CONTROL] Factory reset send failed: {e}")
            return {"status": "error", "message": str(e)}

    def update_controls(
        self,
        exposure: float | int | None = None,
        gain: float | int | None = None,
        focus: int | None = None,
        brightness: int | None = None,
        contrast: int | None = None,
        auto_focus: bool | None = None,
        auto_exposure: bool | None = None,
        reset: bool | None = None,
        control_mode: str | None = None,
    ) -> dict:
        """Update hardware camera controls (Exposure, Gain, Focus, Brightness, Contrast)."""
        if self.is_recording_active():
            logger.warning("[CONTROL] Rejected update_controls — recording is active")
            return {
                "status": "error",
                "locked": True,
                "message": "Camera controls are locked while recording is active",
                "settings": self.get_current_controls(),
            }

        if reset:
            return self.reset_controls()

        # 1. Update internal state
        if control_mode in ("auto", "manual"):
            self.control_mode = control_mode

        if brightness is not None:
            self.current_brightness = max(-50, min(50, int(round(brightness))))

        if contrast is not None:
            self.current_contrast = max(0, min(100, int(round(contrast))))

        if gain is not None:
            self.current_gain = max(100, min(1600, int(round(gain))))

        if focus is not None:
            self.current_focus = max(0, min(255, int(round(focus))))

        if exposure is not None:
            self.current_exposure_us = self._normalize_exposure_us(exposure)

        if auto_exposure is True and control_mode != "manual":
            self.auto_exposure_enabled = True
            self.control_mode = "auto"
        elif auto_exposure is False or (auto_exposure is None and (exposure is not None or gain is not None)):
            self.auto_exposure_enabled = False
            if control_mode != "auto":
                self.control_mode = "manual"

        if auto_focus is True:
            self.auto_focus_enabled = True
        elif auto_focus is False or (auto_focus is None and focus is not None):
            self.auto_focus_enabled = False

        self._rebuild_adjustment_lut()

        if not self._is_running or not self.is_connected or self._control_queue is None:
            return {"status": "ok", "settings": self.get_current_controls()}

        ctrl = dai.CameraControl()
        should_send = False

        # 2. Exposure & Gain Logic
        if auto_exposure is True and self.control_mode == "auto":
            try:
                ctrl.setAutoExposureEnable()
                if self._ae_limit_us is not None:
                    try:
                        ctrl.setAutoExposureLimit(self._ae_limit_us)
                    except Exception:
                        pass
                should_send = True
            except Exception as e:
                logger.warning(f"[CONTROL] setAutoExposureEnable failed: {e}")
        elif self.control_mode == "manual" or auto_exposure is False or (auto_exposure is None and (exposure is not None or gain is not None)):
            try:
                ctrl.setAutoExposureLock(False)
                ctrl.setManualExposure(self.current_exposure_us, self.current_gain)
                should_send = True
            except Exception as e:
                logger.warning(f"[CONTROL] setManualExposure failed: {e}")

        # 3. Focus Logic (Both auto_focus toggle and manual focus position)
        if auto_focus is True and self.control_mode != "manual":
            try:
                ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.CONTINUOUS_VIDEO)
                try:
                    ctrl.setAutoFocusTrigger()
                except Exception:
                    pass
                should_send = True
            except Exception as e:
                logger.warning(f"[CONTROL] setAutoFocusMode failed: {e}")
        elif self.control_mode == "manual" or auto_focus is False or (auto_focus is None and focus is not None):
            try:
                ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.OFF)
                ctrl.setManualFocus(self.current_focus)
                should_send = True
            except Exception as e:
                logger.warning(f"[CONTROL] setManualFocus failed: {e}")

        # 4. Brightness & Contrast use software cv2.LUT (OAK-4 RVC4 ignores hardware setBrightness/setContrast)
        # Send hardware packet only when exposure/gain/focus controls changed.
        if should_send:
            try:
                self._control_queue.send(ctrl)
                logger.info(
                    f"[CONTROL] Dispatched -> mode={self.control_mode}, exp={self.current_exposure_us}µs, "
                    f"gain={self.current_gain} ISO, focus={self.current_focus}, "
                    f"brightness={self.current_brightness}, contrast={self.current_contrast}, "
                    f"auto_exp={self.auto_exposure_enabled}, auto_focus={self.auto_focus_enabled}"
                )
            except Exception as e:
                if "closed" in str(e).lower() or "xlink" in str(e).lower():
                    self._on_device_lost("Control queue closed")
                else:
                    logger.warning(f"[CONTROL] Device send failed: {e}")

        return {"status": "ok", "settings": self.get_current_controls()}

    def save_current_controls_to_db(
        self,
        camera_id: int | None = None,
        control_mode: str | None = None,
        exposure: float | int | None = None,
        gain: float | int | None = None,
        focus: int | None = None,
        brightness: int | None = None,
        contrast: int | None = None,
        auto_exposure: bool | None = None,
        auto_focus: bool | None = None,
    ) -> dict:
        """Apply (if provided) and persist camera control settings to the SQLite cameras table."""
        if self.is_recording_active():
            logger.warning("[CONTROL] Rejected save_current_controls_to_db — recording is active")
            return {
                "status": "error",
                "locked": True,
                "message": "Camera controls are locked while recording is active",
                "settings": self.get_current_controls(),
            }

        target_mode = control_mode.lower() if isinstance(control_mode, str) and control_mode.lower() in ("auto", "manual") else None

        # Sync runtime & hardware state with any explicit values passed by the Save button
        if target_mode == "auto":
            self.update_controls(
                exposure=exposure if exposure is not None else 16,
                gain=gain if gain is not None else 400,
                focus=focus if focus is not None else 120,
                brightness=brightness if brightness is not None else 0,
                contrast=contrast if contrast is not None else 50,
                auto_focus=False,
                auto_exposure=False,
                control_mode="auto",
            )
        elif any(v is not None for v in (target_mode, exposure, gain, focus, brightness, contrast, auto_exposure, auto_focus)):
            self.update_controls(
                exposure=exposure,
                gain=gain,
                focus=focus,
                brightness=brightness,
                contrast=contrast,
                auto_focus=False if target_mode == "manual" else auto_focus,
                auto_exposure=False if target_mode == "manual" else auto_exposure,
                control_mode=target_mode or "manual",
            )

        from app.core.database import SessionLocal
        from app.models.camera_model import Camera
        from app.services import camera_service

        db = SessionLocal()
        try:
            cam = None
            resolved_id = camera_id or self._active_camera_id
            if resolved_id is not None:
                cam = db.query(Camera).filter(Camera.id == resolved_id).first()
            if cam is None:
                cam = camera_service.get_camera_config(db)
            if cam is None:
                cam = db.query(Camera).order_by(Camera.id.desc()).first()
            if cam is None:
                return {"status": "error", "message": "No camera record found in database"}

            self._active_camera_id = cam.id
            cam.control_mode = self.control_mode
            if self.control_mode == "auto":
                cam.exposure = 16.0
                cam.gain = 400.0
                cam.focus = 120
                cam.brightness = 0
                cam.contrast = 50
                cam.auto_exposure = False
                cam.auto_focus = False
            else:
                cam.exposure = round(self.current_exposure_us / 1000.0, 2)
                cam.gain = float(self.current_gain)
                cam.focus = int(self.current_focus)
                cam.brightness = int(self.current_brightness)
                cam.contrast = int(self.current_contrast)
                cam.auto_exposure = False
                cam.auto_focus = False

            db.commit()
            db.refresh(cam)

            saved_settings = self.get_current_controls()
            logger.info(
                f"[CONTROL] Saved settings to DB (camera_id={cam.id}): "
                f"mode={cam.control_mode}, exp={cam.exposure}ms, gain={cam.gain}, "
                f"focus={cam.focus}, brightness={cam.brightness}, contrast={cam.contrast}"
            )
            realtime_log_service.add_log(
                "camera",
                "CAMERA",
                f"Saved camera controls ({cam.control_mode}: exp={cam.exposure}ms, ISO {int(cam.gain or 400)}, focus={cam.focus})",
                "success",
            )
            return {
                "status": "ok",
                "message": "Camera settings saved to database",
                "camera_id": cam.id,
                "settings": saved_settings,
            }
        except Exception as e:
            db.rollback()
            logger.error(f"[CONTROL] Failed to save controls to DB: {e}", exc_info=True)
            return {"status": "error", "message": f"Failed to save camera settings: {e}"}
        finally:
            db.close()

    # ==================== Inference ====================
    # Sequence Analyzer Worker — runs continuous SOP Sequence inference.

    def _inference_worker(self, session_id: str, run_id: int = 0) -> None:
        from app.core.app_paths import get_camera_inference_base_dir
        from app.services.inference.camera_inference_service import (
            clear_session,
            finish_session,
            render_annotated_frame,
            render_verdict_card,
            reset_cycle_telemetry,
            run_inference,
        )
        from app.services.inference_recording_service import InferenceRecorder

        logger.info(
            f"[INFERENCE] Thread running — session: {session_id} "
            f"| continuous={self._inference_continuous} | save={self._inference_save_results}"
        )

        # ── Metrics state ──
        fps_counter = 0
        fps_window_start = time.time()
        current_fps = 0.0

        continuous_mode = bool(self._inference_continuous)
        run_dir: str | None = None
        recorder: InferenceRecorder | None = None
        recording_active = False
        sequence_active = False
        seq_num = 0
        sequence_label = ""
        last_annotated = None
        preroll: deque[tuple[float, np.ndarray, dict]] = deque(maxlen=60)
        last_seen_seq = -1
        last_seen_pkt_seq = -1

        def _ensure_run_dir() -> str:
            nonlocal run_dir
            if not run_dir:
                now_dt = datetime.now()
                run_dir = os.path.join(
                    str(get_camera_inference_base_dir(create=True)),
                    now_dt.strftime("%Y-%m-%d"),
                    f"{session_id}_{now_dt.strftime('%H-%M-%S')}",
                )
                os.makedirs(run_dir, exist_ok=True)
            return run_dir

        try:
            while not self._inference_stop.is_set():

                # ── Frame acquisition ──────────────────────────────────────────
                if self._inference_offline:
                    frame = None
                    _got_boundary = False
                    _got_eof = False

                    while not self._inference_stop.is_set():
                        try:
                            item = self._offline_frame_queue.get(timeout=0.1)
                        except Empty:
                            continue

                        if item is None:
                            logger.info("[INFERENCE] All videos processed — inference complete")
                            self._inference_stop.set()
                            _got_eof = True
                            break
                        elif item is _VIDEO_BOUNDARY:
                            from app.services.inference.camera_inference_service import reset_session_for_next_video
                            reset_session_for_next_video(session_id)
                            logger.info("[INFERENCE] Video boundary — session reset, cycle counter carried forward")
                            _got_boundary = True
                            break
                        else:
                            frame = item
                            break

                    if _got_boundary:
                        continue

                    if frame is None:
                        if _got_eof:
                            final_stats = finish_session(session_id) or {}
                            done_result = {
                                **final_stats,
                                "status": "INFERENCE_COMPLETE",
                                "done": True,
                                "metrics": {
                                    "fps": round(current_fps, 1),
                                    "gpu_pct": round(self._gpu_usage, 1),
                                    "latency_ms": 0,
                                },
                            }
                            self._push_inference_event(done_result, critical=True)
                        break
                    self._latest_bgr = frame
                else:
                    # On-demand NV12 -> BGR conversion: convert ONLY the frame passed to ML
                    # rather than converting all 30 FPS in _convert_loop while ML runs ~8 FPS.
                    pkt = self._latest_raw_pkt
                    pkt_seq = self._latest_raw_pkt_seq
                    if pkt is not None and pkt_seq != last_seen_pkt_seq:
                        last_seen_pkt_seq = pkt_seq
                        try:
                            frame = self._packet_to_bgr(pkt)
                        except Exception as conv_err:
                            logger.warning(f"[INFERENCE] Frame decode failed: {conv_err}")
                            continue
                        if frame is None:
                            continue
                        self._latest_bgr = frame
                    elif self._latest_bgr is not None and self._latest_bgr_seq != last_seen_seq:
                        last_seen_seq = self._latest_bgr_seq
                        frame = self._latest_bgr
                    else:
                        time.sleep(0.004)
                        continue

                # Check live save toggle dynamically so turning Save OFF stops writes immediately.
                save_enabled = bool(self._inference_save_results)
                if not save_enabled:
                    if recorder is not None:
                        logger.info(f"[INFERENCE] Save toggled OFF mid-cycle — discarding {sequence_label or 'pending'}")
                        recorder.discard()
                        recorder = None
                    recording_active = False
                    last_annotated = None
                    preroll.clear()

                # ── Run inference on exact frame passed to ML ──
                raw_ml_frame = frame
                want_draw = save_enabled and ((not continuous_mode) or sequence_active)
                t_start = time.perf_counter()
                infer_res = run_inference(
                    raw_ml_frame,
                    session_id,
                    video_name=self._current_video_name,
                    model_name=getattr(self, "_current_model_name", None),
                    cycle_mode=continuous_mode,
                    draw_annotated=want_draw,
                    save_results=save_enabled,
                )
                latency_ms = (time.perf_counter() - t_start) * 1000

                if infer_res is None:
                    logger.warning("❌ [INFERENCE] run_inference returned None")
                    continue

                if isinstance(infer_res, tuple):
                    result, annotated_frame = infer_res
                else:
                    result, annotated_frame = infer_res, raw_ml_frame

                if not isinstance(result, dict):
                    logger.warning("❌ [INFERENCE] run_inference result is not a dict")
                    continue

                # ── FPS calculation ────────────────────────────────────────────
                fps_counter += 1
                now = time.time()
                elapsed = now - fps_window_start
                if elapsed >= 0.5:
                    current_fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_window_start = now

                gpu_pct = self._gpu_usage
                result["metrics"] = {
                    "fps": round(current_fps, 1),
                    "gpu_pct": round(gpu_pct, 1),
                    "latency_ms": round(latency_ms, 1),
                }

                # ── Continuous cycle transitions & per-sequence recording ──────
                cycle_state = str(result.get("cycle_state") or "").upper()
                cycle_reason = result.get("cycle_reason") or ""
                cycle_done = bool(result.get("cycle_done")) or (cycle_state in ("COMPLETED", "ABORTED"))

                if continuous_mode and cycle_state:
                    if cycle_state == "ACTIVE" and not sequence_active:
                        seq_num += 1
                        sequence_label = f"sequence_{seq_num:03d}"
                        sequence_active = True
                        logger.info(
                            f"[INFERENCE] {sequence_label} started ({cycle_reason or 'unit_arrived'})"
                        )
                        if save_enabled:
                            h, w = raw_ml_frame.shape[:2]
                            rec_fmt = self._resolve_recording_format()
                            recorder = InferenceRecorder(
                                session_id=session_id,
                                width=w,
                                height=h,
                                fps=self._configured_fps,
                                recording_format=rec_fmt,
                                run_dir=_ensure_run_dir(),
                                sequence_label=sequence_label,
                                record_raw=True,
                                record_processed=True,
                            )
                            recording_active = True
                            now_mono = time.monotonic()
                            recent = [(t_m, rf, r_res) for (t_m, rf, r_res) in preroll if (now_mono - t_m) <= 1.5]
                            origin_t = recent[0][0] if recent else now_mono
                            recorder._start_mono = origin_t
                            for t_m, rf, r_res in recent:
                                af = render_annotated_frame(rf, r_res)
                                recorder.write(rf, af, pts_ms=int((t_m - origin_t) * 1000))
                            if not want_draw:
                                annotated_frame = render_annotated_frame(raw_ml_frame, result)
                        preroll.clear()
                    elif not sequence_active and cycle_state == "WAITING" and save_enabled:
                        preroll.append((time.monotonic(), raw_ml_frame, result))

                    result["sequence_index"] = seq_num if sequence_active else None
                    result["sequence_name"] = sequence_label if sequence_active else None

                    # While WAITING between cycles (e.g. finished box still on table), keep sidebar
                    # clean so table-clearing detections do not flash false OUT OF ORDER alerts.
                    if cycle_state == "WAITING" and not sequence_active:
                        result["status"] = "INSPECTING"
                        result["ml_status"] = "INSPECTING"
                        result["sequence"] = []
                        result["order_done"] = []
                        result["in_progress"] = []
                        result["warnings"] = []
                        result["steps_done"] = 0
                        result["verdict"] = None
                        result["anomalies"] = []
                        result["final"] = False
                else:
                    # Offline / single-cycle fallback recording
                    record_flag = bool(
                        result.get("steps_done") or result.get("in_progress") or result.get("warnings")
                    )
                    if save_enabled and record_flag and not recording_active:
                        seq_num = max(1, seq_num + 1)
                        sequence_label = f"sequence_{seq_num:03d}"
                        sequence_active = True
                        h, w = raw_ml_frame.shape[:2]
                        recorder = InferenceRecorder(
                            session_id=session_id,
                            width=w,
                            height=h,
                            fps=self._configured_fps,
                            recording_format=self._resolve_recording_format(),
                            run_dir=_ensure_run_dir(),
                            sequence_label=sequence_label,
                            record_raw=True,
                            record_processed=True,
                        )
                        recording_active = True
                    elif save_enabled and (not record_flag) and recording_active:
                        if recorder:
                            recorder.stop(final_status="NORMAL")
                        recorder = None
                        recording_active = False
                        sequence_active = False

                result["saving_enabled"] = save_enabled

                if self._inference_offline:
                    result["frame_index"] = self._offline_frame_index
                    result["total_frames"] = self._offline_total_frames
                    result["video_index"] = self._current_video_idx
                    result["total_videos"] = self._total_videos
                    result["video_name"] = self._current_video_name
                    result["_raw_frame"] = frame
                else:
                    result["_raw_frame"] = raw_ml_frame

                if recording_active and recorder is not None:
                    recorder.write(raw_ml_frame, annotated_frame)
                    last_annotated = annotated_frame

                # Finalize cycle using ML 1.0.22 auto_next verdict (ML returns instant _live_verdict on result)
                if continuous_mode and cycle_done and sequence_active:
                    verdict = dict(result.get("cycle_verdict") or {})
                    # Enrich 1.0.22 _live_verdict steps ({step, label, done}) with status + done_s from last frame
                    if isinstance(verdict.get("steps"), list):
                        live_seq_by_step = {
                            int(item["step"]): item
                            for item in (result.get("sequence") or [])
                            if isinstance(item, dict) and item.get("step") is not None
                        }
                        enriched_steps = []
                        for st in verdict["steps"]:
                            if not isinstance(st, dict):
                                continue
                            s_copy = dict(st)
                            try:
                                sid = int(s_copy.get("step") or 0)
                            except Exception:
                                sid = 0
                            live_item = live_seq_by_step.get(sid) or {}
                            if not s_copy.get("status"):
                                live_kind = str(live_item.get("kind") or "").lower()
                                if live_kind in ("out_of_order", "out of order") or live_item.get("in_order") is False:
                                    s_copy["status"] = "OUT OF ORDER"
                                elif s_copy.get("done") is True:
                                    s_copy["status"] = "OK"
                                else:
                                    s_copy["status"] = "MISSING"
                            if s_copy.get("done_s") is None and live_item.get("t") is not None:
                                s_copy["done_s"] = live_item.get("t")
                            enriched_steps.append(s_copy)
                        verdict["steps"] = enriched_steps

                    if cycle_state == "ABORTED" and int(verdict.get("steps_done") or result.get("steps_done") or 0) == 0:
                        final_status = "ABORTED"
                    else:
                        default_status = "ANOMALY" if cycle_state == "ABORTED" else "NORMAL"
                        final_status = str(verdict.get("verdict") or default_status).upper()

                    saved_dir = None
                    if save_enabled and recorder is not None:
                        if last_annotated is not None and verdict.get("verdict") is not None:
                            card = render_verdict_card(last_annotated, verdict)
                            if card is not None:
                                recorder.append_card(card, duration_s=2.0)
                        payload_json = {
                            **verdict,
                            "sequence_index": seq_num,
                            "sequence_name": sequence_label,
                            "cycle_state": cycle_state,
                            "cycle_reason": cycle_reason,
                            "final_status": final_status,
                            "cycle_counts": result.get("cycle_counts"),
                        }
                        saved_dir = recorder.stop(final_status=final_status, verdict=payload_json)
                        recorder = None
                    reset_cycle_telemetry(session_id)
                    recording_active = False
                    sequence_active = False
                    last_annotated = None
                    preroll.clear()

                    seq_event = {
                        **verdict,
                        "session_id": session_id,
                        "kind": "camera",
                        "model": result.get("model") or verdict.get("model"),
                        "sequence_completed": True,
                        "sequence_index": seq_num,
                        "sequence_name": sequence_label,
                        "cycle_state": cycle_state,
                        "cycle_reason": cycle_reason,
                        "verdict": final_status,
                        "order_done": verdict.get("sequence") or result.get("order_done") or [],
                        "cycle_counts": result.get("cycle_counts"),
                        "output_dir": saved_dir,
                        "saving_enabled": save_enabled,
                        "metrics": result.get("metrics"),
                        "done": False,
                    }
                    self._push_inference_event(seq_event, critical=True)
                    logger.info(
                        f"[INFERENCE] {sequence_label} finalized ({final_status}) | saved={saved_dir or 'none'}"
                    )
                else:
                    # Push per-frame result when not on a terminal transition (transition sends seq_event cleanly)
                    self._push_inference_event(result)

        except Exception as e:
            logger.error(f"[INFERENCE] Thread error: {e}", exc_info=True)
        finally:
            discard_idle = bool(continuous_mode and not sequence_active and recorder is None)
            if recorder is not None:
                logger.info(f"[INFERENCE] Finalizing active recorder ({sequence_label or 'sequence'}) on exit")
                final_verdict = None
                try:
                    final_verdict = finish_session(session_id)
                except Exception:
                    pass
                if (
                    last_annotated is not None
                    and isinstance(final_verdict, dict)
                    and final_verdict.get("verdict") is not None
                ):
                    card = render_verdict_card(last_annotated, final_verdict)
                    if card is not None:
                        recorder.append_card(card, duration_s=2.0)
                end_status = str((final_verdict or {}).get("verdict") or "STOPPED").upper()
                recorder.stop(final_status=end_status, verdict=final_verdict)
            try:
                clear_session(session_id, discard_unfinished=discard_idle)
            except Exception as cleanup_err:
                logger.warning(f"[INFERENCE] clear_session on worker exit failed: {cleanup_err}")
            if self._inference_thread is threading.current_thread():
                self._inference_thread = None
            if run_id == self._inference_run_id:
                self._inference_cleanup_event.set()
            logger.info(f"[INFERENCE] Thread ended — session: {session_id}")

    def _inference_watchdog(self, session_id: str, run_id: int = 0) -> None:
        """Restarts the online inference worker thread if it dies unexpectedly
        (uncaught exception) without an explicit stop_inference() call.

        Without this, an uncaught error in the worker (e.g. a locked SQLite
        read) silently ends the thread while capture threads and the FastAPI
        process keep running — the dashboard then stops receiving updates
        with no visible crash. Offline (video file) runs are not restarted
        since replaying from the correct frame position isn't safe to do
        automatically.
        """
        max_restarts = 5
        restarts = 0

        while not self._inference_stop.wait(timeout=5.0):
            if run_id != self._inference_run_id:
                break
            if self._inference_offline:
                continue

            thread = self._inference_thread
            if thread is None or thread.is_alive():
                continue

            if restarts >= max_restarts:
                logger.critical(
                    f"[INFERENCE] Worker died {restarts} times — giving up "
                    f"auto-restart for session: {session_id}"
                )
                break

            restarts += 1
            logger.error(
                f"[INFERENCE] Worker thread died unexpectedly — "
                f"restarting (attempt {restarts}/{max_restarts}) for session: {session_id}"
            )

            self._inference_cleanup_event.clear()
            new_thread = threading.Thread(
                target=self._inference_worker,
                args=(session_id, run_id),
                name="oak-inference",
                daemon=True,
            )
            self._inference_thread = new_thread
            new_thread.start()

        logger.info(f"[INFERENCE] Watchdog stopped — session: {session_id}")

    # ==================== Offline Frame Feed ====================

    def _offline_loop(self, video_paths: list[str]) -> None:
        """Reads frames from one or more video files sequentially and pushes each into
        _offline_frame_queue.  Blocks if inference can't keep up — guarantees every frame
        is processed exactly once.  A _VIDEO_BOUNDARY sentinel is placed between videos so
        the inference worker can reset session state.  A final None sentinel signals EOF.
        """
        total = len(video_paths)
        self._total_videos = total
        logger.info(f"[OFFLINE] Thread running — {total} video(s)")

        try:
            for idx, video_path in enumerate(video_paths):
                if self._offline_stop.is_set():
                    break

                self._current_video_idx = idx + 1
                self._current_video_name = os.path.basename(video_path)

                logger.info(f"[OFFLINE] Video {idx + 1}/{total}: {video_path}")

                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    logger.error(f"[OFFLINE] Failed to open video: {video_path}")
                    continue

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
                width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                self._offline_frame_index  = 0
                self._offline_total_frames = total_frames

                logger.info(f"[OFFLINE] {width}x{height} | fps={fps:.1f} | total_frames={total_frames}")

                frames_read = 0
                try:
                    while not self._offline_stop.is_set():
                        ret, frame = cap.read()
                        if not ret:
                            logger.info(f"[OFFLINE] EOF — frames_read={frames_read}")
                            break

                        frames_read += 1
                        self._offline_frame_index = frames_read

                        # Block here if inference is behind — no frames are skipped
                        while not self._offline_stop.is_set():
                            try:
                                self._offline_frame_queue.put(frame, timeout=0.1)
                                break
                            except Exception:
                                continue

                        if frames_read % 100 == 0:
                            logger.info(
                                f"[OFFLINE] frames_read={frames_read} | "
                                f"queue_size={self._offline_frame_queue.qsize()}"
                            )
                finally:
                    cap.release()

                # Between videos: boundary sentinel so inference worker resets state
                if idx < total - 1 and not self._offline_stop.is_set():
                    self._offline_frame_queue.put(_VIDEO_BOUNDARY)
                    logger.info(f"[OFFLINE] Video {idx + 1} done — boundary sentinel sent")

        except Exception as e:
            logger.error(f"[OFFLINE] Thread error: {e}", exc_info=True)
        finally:
            # Final EOF sentinel — inference worker will push INFERENCE_COMPLETE to WS
            self._offline_frame_queue.put(None)
            self._offline_stop.set()
            logger.info(f"[OFFLINE] Thread ended — processed {total} video(s)")

    def _start_offline_thread(self, video_paths: list[str]) -> bool:
        # If thread exists but is dead (finished naturally), clean it up first
        if self._offline_thread is not None and not self._offline_thread.is_alive():
            self._offline_thread = None
            self._offline_stop.clear()

        if self._offline_thread and self._offline_thread.is_alive():
            logger.warning("[OFFLINE] Thread already running")
            return True

        if not video_paths:
            logger.error("[OFFLINE] No video paths provided")
            return False

        # ALWAYS drain the queue before starting — catches stale sentinels
        # from threads that finished after stop_inference returned
        drained = 0
        while not self._offline_frame_queue.empty():
            try:
                self._offline_frame_queue.get_nowait()
                drained += 1
            except Exception:
                break
        if drained:
            logger.info(f"[OFFLINE] Drained {drained} stale items from previous run")

        self._offline_stop.clear()
        self._inference_stop.clear()  # also clear this — late EOF may have set it

        # Quick readability check on the first video only
        cap_check = cv2.VideoCapture(video_paths[0])
        if not cap_check.isOpened():
            cap_check.release()
            logger.error(f"[OFFLINE] First video not readable: {video_paths[0]}")
            return False
        cap_check.release()

        self._offline_thread = threading.Thread(
            target=self._offline_loop,
            args=(video_paths,),
            name="oak-offline",
            daemon=True,
        )
        self._offline_thread.start()
        logger.info(f"[OFFLINE] Thread started — {len(video_paths)} video(s), first: {video_paths[0]}")
        return True

    # def _stop_offline_thread(self) -> None:
    #     if not (self._offline_thread and self._offline_thread.is_alive()):
    #         return

    #     logger.info("[OFFLINE] Stopping thread...")
    #     self._offline_stop.set()
    #     self._offline_thread.join(timeout=5.0)
    #     if self._offline_thread.is_alive():
    #         logger.warning("[OFFLINE] Thread did not stop in time")
    #     self._offline_thread = None
    #     self._latest_bgr = None
    #     logger.info("[OFFLINE] Thread stopped")
    
    def _stop_offline_thread(self) -> None:
        if self._offline_thread is None:
            return

        logger.info("[OFFLINE] Stopping thread...")
        self._offline_stop.set()

        if self._offline_thread.is_alive():
            self._offline_thread.join(timeout=5.0)
            if self._offline_thread.is_alive():
                logger.warning("[OFFLINE] Thread did not stop in time")

        # Drain queue so inference worker unblocks
        while not self._offline_frame_queue.empty():
            try:
                self._offline_frame_queue.get_nowait()
            except Exception:
                break

        self._offline_thread = None
        self._latest_bgr = None
        self._offline_stop.clear()
        logger.info("[OFFLINE] Thread stopped")

    @staticmethod
    def _is_critical_ws_payload(item: dict) -> bool:
        return bool(
            item.get("sequence_completed")
            or item.get("sequence_history_sync")
            or item.get("done")
        )

    def _upsert_sequence_history(self, entry: dict) -> None:
        idx = entry.get("sequence_index")
        rest = [e for e in self._inference_history if e.get("sequence_index") != idx]
        self._inference_history = [entry, *rest][:50]

    def _dispatch_inference_payload(self, result: dict, critical: bool = False) -> None:
        """Broadcast one inference message to all active WebSocket subscriber queues (runs on event loop)."""
        if not self._inference_ws_active:
            return

        if result.get("sequence_completed"):
            order_done = result.get("order_done") or result.get("sequence") or []
            steps_list = result.get("steps")
            entry = {
                "sequence_index": int(result.get("sequence_index") or 1),
                "sequence_name": str(result.get("sequence_name") or ""),
                "verdict": str(result.get("verdict") or result.get("cycle_state") or "COMPLETED").upper(),
                "cycle_reason": result.get("cycle_reason"),
                "output_dir": result.get("output_dir"),
                "order_done": list(order_done) if isinstance(order_done, list) else [],
                "steps_done": len(order_done) if isinstance(order_done, list) else 0,
                "steps_total": len(steps_list) if isinstance(steps_list, list) else None,
                "completed_at": time.strftime("%I:%M:%S %p").lstrip("0"),
            }
            self._upsert_sequence_history(entry)
            if isinstance(result.get("cycle_counts"), dict):
                self._inference_cycle_counts = dict(result["cycle_counts"])

        with self._inference_sub_lock:
            subs = list(self._inference_subscribers)

        for q in subs:
            if not q.full():
                try:
                    q.put_nowait(result)
                    continue
                except asyncio.QueueFull:
                    pass

            if critical:
                # Preserve critical lifecycle events while evicting oldest non-critical frames.
                kept: list[dict] = []
                while not q.empty():
                    try:
                        item = q.get_nowait()
                        if self._is_critical_ws_payload(item):
                            kept.append(item)
                    except asyncio.QueueEmpty:
                        break
                for k_item in kept[-(q.maxsize - 1):] if q.maxsize > 1 else []:
                    try:
                        q.put_nowait(k_item)
                    except asyncio.QueueFull:
                        break
                try:
                    q.put_nowait(result)
                except asyncio.QueueFull:
                    pass
            else:
                # Drop oldest non-critical frame for normal telemetry.
                drained: list[dict] = []
                dropped_frame = False
                while not q.empty():
                    try:
                        item = q.get_nowait()
                        if not dropped_frame and not self._is_critical_ws_payload(item):
                            dropped_frame = True
                            continue
                        drained.append(item)
                    except asyncio.QueueEmpty:
                        break
                for d_item in drained:
                    try:
                        q.put_nowait(d_item)
                    except asyncio.QueueFull:
                        break
                if dropped_frame or not q.full():
                    try:
                        q.put_nowait(result)
                    except asyncio.QueueFull:
                        pass

    def _push_inference_event(self, result: dict, critical: bool = False) -> None:
        loop = self._inference_loop
        if not self._inference_ws_active or loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._dispatch_inference_payload, result, critical)
        except RuntimeError:
            pass

    def subscribe_inference_ws(self) -> asyncio.Queue | None:
        if not self._inference_ws_active:
            return None
        q: asyncio.Queue = asyncio.Queue(maxsize=32)
        with self._inference_sub_lock:
            if not self._inference_ws_active:
                return None
            if self._inference_history:
                try:
                    q.put_nowait(
                        {
                            "sequence_history_sync": True,
                            "completed_sequences": list(self._inference_history),
                            "cycle_counts": dict(self._inference_cycle_counts) if self._inference_cycle_counts else None,
                            "done": False,
                        }
                    )
                except asyncio.QueueFull:
                    pass
            self._inference_subscribers.add(q)
        return q

    def unsubscribe_inference_ws(self, q: asyncio.Queue | None) -> None:
        if q is None:
            return
        with self._inference_sub_lock:
            self._inference_subscribers.discard(q)

    def _collect_folder_videos(self, folder_path: str) -> list[str]:
        """Return sorted list of video file paths found directly inside folder_path."""
        VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v'}
        if not os.path.isdir(folder_path):
            logger.error(f"[OFFLINE] Not a directory: {folder_path}")
            return []
        videos = [
            os.path.join(folder_path, name)
            for name in sorted(os.listdir(folder_path))
            if os.path.splitext(name)[1].lower() in VIDEO_EXTENSIONS
        ]
        logger.info(f"[OFFLINE] Found {len(videos)} video(s) in: {folder_path}")
        return videos

    def start_inference(
        self,
        session_id: str,
        loop: asyncio.AbstractEventLoop,
        offline: bool = False,
        video_path: str | None = None,
        folder_path: str | None = None,
        model_name: str | None = None,
        save_results: bool | None = None,
        continuous: bool = True,
    ) -> dict:
        with self._inference_lifecycle_lock:
            if self._inference_thread and self._inference_thread.is_alive() and not self._inference_stop.is_set():
                self._inference_loop = loop
                self._inference_ws_active = True
                logger.warning("[INFERENCE] Already running")
                return {"status": "already_running"}

        if (self._inference_thread and self._inference_thread.is_alive()) or not self._inference_cleanup_event.is_set():
            logger.info("[INFERENCE] Waiting for previous stopping session to release GPU...")
            if not self._inference_cleanup_event.wait(timeout=75.0):
                msg = "Previous camera inference is still finishing cleanup on GPU — please try again in a moment"
                logger.warning(f"[INFERENCE] {msg}")
                return {"status": "error", "message": msg}
            old_t = self._inference_thread
            if old_t and old_t.is_alive():
                old_t.join(timeout=5.0)
                if old_t.is_alive():
                    msg = "Previous inference thread did not exit in time — please try again"
                    logger.warning(f"[INFERENCE] {msg}")
                    return {"status": "error", "message": msg}

        with self._inference_lifecycle_lock:
            if self._inference_thread and self._inference_thread.is_alive():
                if not self._inference_stop.is_set():
                    self._inference_loop = loop
                    self._inference_ws_active = True
                    return {"status": "already_running"}
                return {"status": "error", "message": "Previous inference is still stopping — please try again"}

            logger.info(f"[INFERENCE] Mode: {'OFFLINE' if offline else 'ONLINE'} — session: {session_id} — model: {model_name}")

            # Enable pub-sub broadcast FIRST so the WebSocket can connect even if validation fails.
            from app.core.app_paths import get_bool_setting
            self._inference_run_id += 1
            run_id = self._inference_run_id
            self._inference_session_id = session_id
            self._inference_loop = loop
            self._inference_offline = offline
            self._current_model_name = model_name
            self._inference_save_results = (
                get_bool_setting("save_camera_inference", True)
                if save_results is None
                else bool(save_results)
            )
            self._inference_continuous = bool(continuous) and (not offline)
            self._inference_history = []
            self._inference_cycle_counts = None
            with self._inference_sub_lock:
                self._inference_subscribers.clear()
                self._inference_ws_active = True

            def _push_error(msg: str) -> None:
                self._push_inference_event({"status": "ERROR", "error": msg, "done": True}, critical=True)

            if offline:
                if folder_path:
                    video_paths = self._collect_folder_videos(folder_path)
                    if not video_paths:
                        msg = f"No video files found in folder: {folder_path}"
                        logger.error(f"[INFERENCE] {msg}")
                        _push_error(msg)
                        return {"status": "error", "message": msg}
                    logger.info(f"[INFERENCE] Folder mode — {len(video_paths)} video(s): {folder_path}")
                elif video_path:
                    if not os.path.isfile(video_path):
                        msg = f"Video file not found: {video_path}"
                        logger.error(f"[INFERENCE] {msg}")
                        _push_error(msg)
                        return {"status": "error", "message": msg}
                    video_paths = [video_path]
                    logger.info(f"[INFERENCE] Single video mode: {video_path}")
                else:
                    msg = "video_path or folder_path is required for offline mode"
                    logger.error(f"[INFERENCE] {msg}")
                    _push_error(msg)
                    return {"status": "error", "message": msg}

                if not self._start_offline_thread(video_paths):
                    msg = "Could not open video(s)"
                    logger.error(f"[INFERENCE] {msg}")
                    _push_error(msg)
                    return {"status": "error", "message": msg}
            else:
                # Online mode: feed _latest_bgr from camera capture threads (unchanged)
                if not self._is_running:
                    msg = "Pipeline not started"
                    _push_error(msg)
                    return {"status": "error", "message": msg}
                if not (self._hires_thread and self._hires_thread.is_alive()):
                    logger.info("[INFERENCE] Capture threads not running — starting now")
                    self._start_capture_threads()

            self._inference_stop.clear()
            self._inference_cleanup_event.clear()
            self._inference_thread = threading.Thread(
                target=self._inference_worker,
                args=(session_id, run_id),
                name="oak-inference",
                daemon=True,
            )
            self._start_gpu_sampler()
            self._inference_thread.start()

            if not offline:
                self._inference_watchdog_thread = threading.Thread(
                    target=self._inference_watchdog,
                    args=(session_id, run_id),
                    name="oak-inference-watchdog",
                    daemon=True,
                )
                self._inference_watchdog_thread.start()

            logger.info(f"[INFERENCE] Started — session: {session_id} | offline: {offline}")
            return {
                "status": "started",
                "mode": "offline" if offline else "online",
                "total_videos": self._total_videos if offline else 1,
            }

    def stop_inference(self) -> dict:
        from app.services.inference.camera_inference_service import clear_session

        logger.info("[INFERENCE] Stopping...")
        self._inference_stop.set()

        # Stop offline feed thread immediately so it stops queueing frames
        if self._offline_thread and self._offline_thread.is_alive():
            self._stop_offline_thread()

        with self._inference_lifecycle_lock:
            prev_session_id = self._inference_session_id
            self._inference_watchdog_thread = None
            self._push_inference_event({"status": "stopped", "done": True}, critical=True)
            with self._inference_sub_lock:
                self._inference_ws_active = False
            self._inference_session_id = None
            self._inference_offline = False

            # Wait briefly for the worker thread (including its finally clear_session) to finish cleanly.
            # If it takes longer (e.g. heavy stop_cycle cleanup), return now while the worker thread
            # itself finishes clear_session() and sets _inference_cleanup_event before any new start runs.
            if self._inference_thread and self._inference_thread.is_alive():
                self._inference_cleanup_event.wait(timeout=2.0)

            if self._inference_cleanup_event.is_set():
                if self._inference_thread and not self._inference_thread.is_alive():
                    self._inference_thread = None
                if prev_session_id:
                    clear_session(prev_session_id)
            else:
                logger.warning(
                    "[INFERENCE] Worker thread still stopping on GPU -- cleanup will complete on "
                    "worker exit before the next inference starts."
                )

        streaming_active = bool(self._is_streaming or self._stream_subscribers or (self._stream_queue is not None))
        recording_active = self._active_recording is not None
        # Keep capture threads alive if streaming or camera pipeline is running
        if not streaming_active and not recording_active and not self._is_running:
            logger.info("[INFERENCE] Camera not streaming or running — stopping capture threads")
            self._stop_capture_threads()
        else:
            logger.info(f"[INFERENCE] Camera active (streaming={streaming_active}, recording={recording_active}, running={self._is_running}) — keeping capture threads running")

        logger.info("[INFERENCE] Stopped")
        self._stop_gpu_sampler()
        # ── Reset offline thread reference if it finished naturally ──
        if self._offline_thread is not None and not self._offline_thread.is_alive():
            self._offline_thread = None
            self._offline_stop.clear()
            # Drain any leftover sentinel from previous EOF
            while not self._offline_frame_queue.empty():
                try:
                    self._offline_frame_queue.get_nowait()
                except Exception:
                    break
        return {"status": "stopped"}

    async def get_inference_result(self, queue: asyncio.Queue | None = None, timeout: float = 1.0) -> dict | None:
        if queue is None:
            return None
        try:
            return await asyncio.wait_for(queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    # ==================== Recording ====================

    def _resolve_recording_path(self) -> str | None:
        return None

    def _resolve_recording_format(self, override: str | None = None) -> str:
        if override and override.strip():
            return override.strip().upper()
        try:
            from app.core.database import SessionLocal
            from app.models.camera_model import Camera
            db = SessionLocal()
            try:
                cam = db.query(Camera).first()
                fmt = getattr(cam, "recording_format", None)
                if fmt and isinstance(fmt, str) and fmt.strip():
                    return fmt.strip().upper()
            finally:
                db.close()
        except Exception:
            pass
        return "MP4"

    def start_recording(
        self,
        session_id: str,
        width: int,
        height: int,
        fps: float,
        root_path: str | None = None,
        recording_format: str | None = None,
    ) -> str:
        from app.services.recording_service import start_recording as _start, active_recordings

        resolved_root = root_path or self._resolve_recording_path()
        rec_fmt = self._resolve_recording_format(recording_format)

        # Ensure recording resolution matches the actual camera pipeline to prevent PyAV rescaling
        if hasattr(self, "_pipeline_width") and self._pipeline_width and hasattr(self, "_pipeline_height") and self._pipeline_height:
            if (width, height) != (self._pipeline_width, self._pipeline_height):
                logger.warning(
                    f"[RECORD] Requested resolution {width}x{height} differs from camera pipeline "
                    f"{self._pipeline_width}x{self._pipeline_height} — overriding to match camera."
                )
                width = self._pipeline_width
                height = self._pipeline_height

        if self._latest_bgr is not None:
            actual_h, actual_w = self._latest_bgr.shape[:2]
            if (width, height) != (actual_w, actual_h):
                logger.warning(f"[RECORD] Resolution adjusted to actual frame size: {actual_w}x{actual_h}")
                width, height = actual_w, actual_h

        logger.info(f"[RECORD] Starting recording — session: {session_id}, {width}x{height} @ {fps}fps | format={rec_fmt}")
        logger.info(f"[RECORD] Pipeline running: {self._is_running}")
        logger.info(
            f"[RECORD] Threads — mjpeg: {bool(self._mjpeg_thread and self._mjpeg_thread.is_alive())} | "
            f"hires: {bool(self._hires_thread and self._hires_thread.is_alive())} | "
            f"convert: {bool(self._convert_thread and self._convert_thread.is_alive())} | "
            f"record: {bool(self._record_thread and self._record_thread.is_alive())}"
        )
        realtime_log_service.add_log(
            "record",
            "RECORD",
            f"Recording started: Session {session_id} ({rec_fmt})",
            "success"
        )

        # Start capture threads if not already running (e.g. recording without streaming)
        if not (self._hires_thread and self._hires_thread.is_alive()) or not (self._record_thread and self._record_thread.is_alive()):
            logger.info("[RECORD] Step 1 — capture/recording threads not running, starting now")
            self._start_capture_threads()
            self._enforce_ae_limit()
            logger.info(f"[RECORD] Step 2 — AE limit enforced | configured_fps={self._configured_fps} | ae_limit_us={self._ae_limit_us}")
        else:
            logger.info("[RECORD] Capture & recording threads already running (AE limit already applied at stream start)")

        # Re-apply and lock active camera controls (exposure, gain, focus, brightness, contrast, AWB)
        # so sensor parameters cannot vary or drift during recording.
        self._apply_current_controls_to_hardware(lock_awb=True)

        path = _start(session_id, width, height, fps, resolved_root, rec_fmt)
        self._active_recording = active_recordings.get(session_id)

        if self._active_recording is None:
            logger.error("[RECORD] Failed to get recording session from active_recordings!")
        else:
            logger.info(f"[RECORD] Session active — packets will be fed via dedicated _record_convert_loop → path: {path}")

        return path

    def stop_recording(self, session_id: str) -> dict:
        from app.services.recording_service import stop_recording as _stop

        logger.info(f"[RECORD] Stopping recording — session: {session_id}")
        realtime_log_service.add_log(
            "record",
            "RECORD",
            f"Recording stopped: Session {session_id}",
            "success"
        )

        with self._recording_stop_lock:
            rec = self._active_recording
            if rec is None:
                cached = self._completed_recordings.get(session_id)
                if cached:
                    return cached

            # Clear _active_recording first so _hires_loop stops enqueueing new packets
            # for this session, then wait for all already-captured packets to finish
            # converting before stopping and flushing the encoder worker.
            if rec is not None and getattr(rec, "session_id", session_id) == session_id:
                self._active_recording = None
                logger.info(
                    f"[RECORD] Draining pending capture packets "
                    f"(capture_pending={getattr(rec, '_capture_packets_pending', 0)}, "
                    f"encoder_queue={rec.frame_queue.qsize()})"
                )
                drain_deadline = time.monotonic() + 5.0
                while (
                    getattr(rec, "_capture_packets_pending", 0) > 0
                    and self._record_thread is not None
                    and self._record_thread.is_alive()
                    and time.monotonic() < drain_deadline
                ):
                    time.sleep(0.005)
            else:
                self._active_recording = None

            result = _stop(session_id)
            if not result:
                # Handle harmless duplicate stop requests cleanly
                result = self._completed_recordings.get(session_id, {})
            if result:
                self._completed_recordings[session_id] = result

        logger.info(f"[RECORD] Recording stopped and session cleared → {result}")

        # Release AWB lock while keeping user's active manual/steady exposure & focus intact
        self._apply_current_controls_to_hardware(lock_awb=False)

        # Stop capture threads only if streaming and pipeline are also not active
        streaming_active = bool(self._is_streaming or self._stream_subscribers or (self._stream_queue is not None))
        if not streaming_active and not self._is_running:
            logger.info("[RECORD] No active streaming or running pipeline — stopping capture threads")
            self._stop_capture_threads()
        else:
            logger.info("[RECORD] Streaming/pipeline still active — keeping capture threads running")

        return result

    # ==================== App Lifecycle (connect / disconnect) ====================

    def get_same_device_conflict(self, config) -> str | None:
        """Prevent connecting USB+IP simultaneously for the same physical OAK camera."""
        if not (self._is_running or self.is_connected) or not self._active_connection_type:
            return None

        target_id = getattr(config, "id", None)
        if target_id is not None and self._active_camera_id == target_id:
            return None

        target_ident = str(getattr(config, "ip_address", "") or "").strip()
        target_conn = str(getattr(config, "connection_type", "") or "").strip().lower()
        if target_conn not in ("usb", "ip"):
            target_conn = "ip" if (_is_ip_address(target_ident) or target_ident.lower().endswith(".local")) else "usb"

        active_conn = self._active_connection_type
        if target_conn == active_conn:
            return None

        target_hw_id = str(getattr(config, "hardware_id", "") or "").strip()
        usb_booted_without_id = False
        if not target_hw_id:
            if target_conn == "usb" and len(target_ident) >= 10 and "." not in target_ident and target_ident.lower() not in {"usb", "auto", "localhost"}:
                target_hw_id = target_ident
            else:
                try:
                    resolved = self._resolve_device_info(target_ident, target_conn)
                    target_hw_id = _extract_dai_device_id(resolved)
                    state_str = str(getattr(resolved, "state", "") or "").upper()
                    if target_conn == "usb" and not target_hw_id and (_is_usb_port_path(target_ident) or "BOOTED" in state_str):
                        usb_booted_without_id = True
                except Exception:
                    pass

        same_hw = bool(
            (target_hw_id and self._active_device_id and target_hw_id == self._active_device_id)
            or (active_conn == "ip" and target_conn == "usb" and (usb_booted_without_id or _is_usb_port_path(target_ident)))
        )
        if not same_hw:
            return None

        active_desc = f"IP ({self._active_identifier})" if active_conn == "ip" else f"USB ({self._active_device_id or self._active_identifier or 'USB'})"
        target_desc = "USB" if target_conn == "usb" else f"IP ({target_ident})"
        return (
            f"Same physical camera is already connected via {active_desc}. "
            f"Disconnect it first before connecting via {target_desc} — USB and IP cannot be active at the same time for one camera."
        )

    async def start(self, config) -> dict:
        """App startup — connect configured DB device and build pipeline. Does NOT auto-fallback across devices."""
        if config is None or not getattr(config, "ip_address", None):
            return {
                "status": "error",
                "error_code": "NO_CAMERA_CONFIGURED",
                "message": "No camera configured in database. Please add and connect a camera in Camera Settings.",
            }

        async with self._lifecycle_lock:
            target_id = getattr(config, "id", None)
            if self._is_running and target_id is not None and self._active_camera_id == target_id:
                logger.info("[START] Pipeline already running for active camera")
                return {
                    "status": "already_running",
                    "camera_id": self._active_camera_id,
                    "hardware_id": self._active_device_id,
                    "camera_settings": self.get_current_controls(),
                }

            conflict_msg = self.get_same_device_conflict(config)
            if conflict_msg:
                logger.warning(f"[START] Blocked dual USB/IP connection on same physical camera: {conflict_msg}")
                return {
                    "status": "error",
                    "error_code": "SAME_CAMERA_OTHER_INTERFACE",
                    "message": conflict_msg,
                }

            if self._is_running or self.is_connected:
                logger.info(f"[START] Switching camera ({self._active_camera_id} -> {target_id}); stopping previous instance")
                await asyncio.to_thread(self.stop_inference)
                self._close_stream_queue()
                self._latest_jpeg = None
                await asyncio.to_thread(self._stop_capture_threads)
                await asyncio.to_thread(self._cleanup_pipeline)
                await self.disconnect()

            try:
                self._load_controls_from_config(config)
                conn_type = getattr(config, "connection_type", None)
                if not self.is_connected:
                    if not await self.connect(config.ip_address, connection_type=conn_type):
                        if "already used" in (self._last_connection_error or "").lower() or "in use" in (self._last_connection_error or "").lower():
                            return {
                                "status": "error",
                                "message": self._last_connection_error or "Device is already used by another application/process. Make sure to close all applications/processes using the device before starting a new one.",
                                "error_code": "DEVICE_IN_USE",
                            }
                        return {"status": "error", "message": self._last_connection_error or f"Could not connect to camera {config.ip_address}"}

                self.current_brightness = int(config.brightness if config.brightness is not None else 0)
                self.current_contrast = int(config.contrast if config.contrast is not None else 50)

                if self.device is None:
                    return {"status": "error", "message": "Device not connected"}

                with self._pipeline_lock:
                    pipeline = dai.Pipeline(self.device)
                    self._pipeline = pipeline

                if not self._build_pipeline(pipeline, config):
                    return {"status": "error", "message": "Pipeline build failed"}

                pipeline.start()
                self._is_running = True
                self._active_camera_id = target_id

                # Enforce saved DB controls via runtime control queue right after pipeline starts
                # so camera firmware cannot override initialControl settings.
                if self.control_mode == "auto" and self._ae_limit_us is not None:
                    self._enforce_ae_limit()
                else:
                    self._apply_current_controls_to_hardware()

                logger.info("[START] Pipeline ready — waiting for stream/start")
                realtime_log_service.add_log(
                    "system",
                    "SYSTEM",
                    "Application initialized successfully",
                    "success"
                )
                return {
                    "status": "started",
                    "camera_id": self._active_camera_id,
                    "hardware_id": self._active_device_id,
                    "camera_settings": self.get_current_controls(),
                }

            except Exception as e:
                logger.error(f"[START] Failed: {e}", exc_info=True)
                try:
                    self._cleanup_pipeline()
                    await self.disconnect()
                except Exception:
                    pass
                return {"status": "error", "message": str(e)}

    async def stop(self) -> dict:
        """App shutdown — stop capture threads if running, cleanup pipeline, disconnect device."""
        async with self._lifecycle_lock:
            try:
                await asyncio.to_thread(self.stop_inference)
                
                # If a recording is active, we should attempt to stop it gracefully
                if self._active_recording and getattr(self._active_recording, "session_id", None):
                    await asyncio.to_thread(self.stop_recording, self._active_recording.session_id)
                elif self._inference_session_id:
                    await asyncio.to_thread(self.stop_recording, self._inference_session_id)
                    
                self._close_stream_queue()
                self._latest_jpeg = None
                await asyncio.to_thread(self._stop_capture_threads)
                await asyncio.to_thread(self._cleanup_pipeline)
                await self.disconnect()
                self._active_camera_id = None
                self._active_device_id = None
                self._active_connection_type = None
                self._active_identifier = None
                logger.info("[STOP] Camera stopped")
                realtime_log_service.add_log(
                    "system",
                    "SYSTEM",
                    "Application stopped",
                    "success"
                )
                return {"status": "stopped"}
            except Exception as e:
                logger.error(f"[STOP] Failed: {e}")
                return {"status": "error", "message": str(e)}

    def stop_sync(self) -> None:
        """Synchronous teardown used when deleting the currently active camera."""
        try:
            self.stop_inference()
            if self._active_recording and getattr(self._active_recording, "session_id", None):
                self.stop_recording(self._active_recording.session_id)
            elif self._inference_session_id:
                self.stop_recording(self._inference_session_id)
            self._is_streaming = False
            self._latest_jpeg = None
            self._stop_capture_threads()
            self._cleanup_pipeline()
            if self.device is not None:
                try:
                    self.device.close()
                except Exception:
                    pass
                self.device = None
            self.is_connected = False
            self._active_camera_id = None
            self._active_device_id = None
            self._active_connection_type = None
            self._active_identifier = None
        except Exception as e:
            logger.warning(f"[STOP_SYNC] Teardown error: {e}")

    # ==================== AE Runtime Enforcement ====================

    def _enforce_ae_limit(self) -> None:
        """Send AE shutter limit via runtime control queue.

        initialControl settings are applied at pipeline build time but are often
        overridden by the camera firmware during AE convergence.  Sending the same
        limit again as a runtime CameraControl message after the pipeline is running
        is the authoritative way to cap the shutter and guarantee the configured fps.
        """
        if self._ae_limit_us is None:
            logger.info("[AE] Control mode is manual — no AE limit to enforce")
            return
        if not self._is_running or not self.is_connected or self._control_queue is None:
            return
        try:
            ctrl = dai.CameraControl()
            ctrl.setAutoExposureEnable()
            ctrl.setAutoExposureLimit(self._ae_limit_us)
            self._control_queue.send(ctrl)
            logger.info(
                f"[AE] Runtime AE limit sent: {self._ae_limit_us} µs "
                f"(max shutter = {self._ae_limit_us / 1000:.1f} ms → "
                f"guarantees {self._configured_fps} fps)"
            )
        except Exception as e:
            if "closed" in str(e).lower() or "xlink" in str(e).lower():
                self._on_device_lost("Control queue closed during AE enforcement")
            else:
                logger.warning(f"[AE] Runtime AE limit failed: {e}")

    # ==================== Stream Lifecycle (capture threads) ====================

    async def start_streaming(self) -> dict:
        """User clicks Start Streaming — start the 3 capture threads."""
        if not self._is_running:
            return {"status": "error", "message": "Pipeline not started — call /oak/start first"}

        if not self._start_capture_threads():
            return {"status": "error", "message": "Capture threads failed to start"}

        # Enforce active saved controls via runtime control now that the pipeline is live.
        # This is more reliable than initialControl alone.
        logger.info("[STREAMING] Step 1 — capture threads started")
        if self.control_mode == "auto" and self._ae_limit_us is not None:
            self._enforce_ae_limit()
        else:
            self._apply_current_controls_to_hardware()
        logger.info(f"[STREAMING] Step 2 — Controls enforced | configured_fps={self._configured_fps} | ae_limit_us={self._ae_limit_us}")

        self._is_streaming = True
        logger.info("[STREAMING] Started")
        realtime_log_service.add_log(
            "stream",
            "STREAM",
            "Video stream initialized successfully",
            "success"
        )
        return {"status": "streaming"}

    async def stop_streaming(self) -> dict:
        """User clicks Stop Streaming — close stream queue, stop threads if recording and inference also inactive."""
        self._is_streaming = False
        self._latest_jpeg = None
        for q in list(self._stream_subscribers):
            try:
                q.put_nowait(None)
            except Exception:
                pass
        self._stream_subscribers.clear()
        self._stream_queue = None

        recording_active = self._active_recording is not None
        inference_active = bool(self._inference_thread and self._inference_thread.is_alive())
        if not recording_active and not inference_active:
            logger.info("[STREAMING] No active recording or inference — stopping capture threads")
            await asyncio.to_thread(self._stop_capture_threads)
        else:
            logger.info(f"[STREAMING] Keeping capture threads running (recording={recording_active}, inference={inference_active})")

        logger.info("[STREAMING] Stopped")
        return {"status": "stopped"}

    # ==================== Health ====================

    def health(self) -> dict:
        return {
            "running": self._is_running,
            "connected": self.is_connected,
            "camera_running": self._is_running,
            "is_running": self._is_running,
            "is_connected": self.is_connected,
            "mjpeg_thread": bool(self._mjpeg_thread and self._mjpeg_thread.is_alive()),
            "hires_thread": bool(self._hires_thread and self._hires_thread.is_alive()),
            "convert_thread": bool(self._convert_thread and self._convert_thread.is_alive()),
            "record_thread": bool(self._record_thread and self._record_thread.is_alive()),
            "recording_active": bool(self._active_recording and getattr(self._active_recording, "is_running", False)),
            "inference_thread": bool(self._inference_thread and self._inference_thread.is_alive()),
            "inference_watchdog_thread": bool(self._inference_watchdog_thread and self._inference_watchdog_thread.is_alive()),
            "streaming": self._is_streaming,
            "fps": round(self.current_fps, 1),
            "last_error": getattr(self, "_last_connection_error", None),
            "camera_id": self._active_camera_id,
            "active_device_id": self._active_device_id,
            "active_connection_type": self._active_connection_type,
            "camera_settings": self.get_current_controls(),
        }


oak_camera_service = OakCameraService()