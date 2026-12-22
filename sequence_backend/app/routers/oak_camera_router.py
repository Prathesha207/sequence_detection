import asyncio
import logging
import time
from typing import Optional

import cv2
import numpy as np
import depthai as dai
from fastapi import APIRouter, Depends, Request, WebSocket, WebSocketDisconnect, HTTPException, Body
from starlette.websockets import WebSocketState
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.dependencies import get_db
from app.models.camera_model import Camera
from app.services import camera_service
from app.services.oak_camera_service import oak_camera_service, _depthai_device_enum_lock, classify_dai_device, _is_usb_port_path
from app.services.realtime_log_service import realtime_log_service

logger = logging.getLogger("oak-camera")

router = APIRouter()
_start_lock = asyncio.Lock()



class StartCameraPayload(BaseModel):
    camera_id: Optional[int] = None
    ip_address: Optional[str] = None

# ==================== App Lifecycle ====================

@router.post("/start")
async def start_camera(payload: Optional[StartCameraPayload] = None, db: Session = Depends(get_db)):
    """Connect device configured in DB and build pipeline. Never auto-creates DB rows."""
    if _start_lock.locked():
        return {"status": "already_starting", "message": "Camera start already in progress"}

    async with _start_lock:
        camera = None
        if payload and payload.camera_id:
            camera = db.query(Camera).filter(Camera.id == payload.camera_id).first()
            if not camera:
                return {
                    "status": "error",
                    "error_code": "CAMERA_NOT_FOUND",
                    "message": f"Camera ID {payload.camera_id} does not exist in database.",
                }
        elif payload and payload.ip_address:
            camera = db.query(Camera).filter(Camera.ip_address == payload.ip_address).first()

        if not camera:
            camera = camera_service.get_camera_config(db)

        if not camera or not camera.ip_address:
            msg = "No camera configured in database. Please add and connect a camera in Camera Settings."
            realtime_log_service.add_log("camera", "WARN", msg, "warning")
            return {"status": "error", "error_code": "NO_CAMERA_CONFIGURED", "message": msg}

        try:
            result = await oak_camera_service.start(camera)
            if isinstance(result, dict) and result.get("status") in ("started", "already_running"):
                camera_service.set_active_camera(
                    db,
                    camera.id,
                    hardware_id=result.get("hardware_id") or oak_camera_service._active_device_id,
                )
            return result
        except Exception as e:
            logger.error(f"[API ERROR] POST /oak/start: {e}", exc_info=True)
            realtime_log_service.add_log("camera", "CRASH", f"Start camera failed: {e}", "error")
            raise HTTPException(status_code=500, detail=f"Failed to start camera: {e}")


@router.post("/stop")
async def stop_camera():
    """App shutdown — stop everything and disconnect."""
    try:
        result = await oak_camera_service.stop()
        return result
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/stop: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Stop camera failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stop camera: {e}")


# ==================== Stream Lifecycle ====================

@router.post("/stream/start")
async def start_stream():
    """User clicks Start Streaming — starts the 3 capture threads."""
    try:
        result = await oak_camera_service.start_streaming()
        return result
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/stream/start: {e}", exc_info=True)
        realtime_log_service.add_log("stream", "CRASH", f"Start stream failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to start stream: {e}")


@router.post("/stream/stop")
async def stop_stream():
    """User clicks Stop Streaming — stops capture threads and clears queues."""
    try:
        result = await oak_camera_service.stop_streaming()
        return result
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/stream/stop: {e}", exc_info=True)
        realtime_log_service.add_log("stream", "CRASH", f"Stop stream failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stop stream: {e}")


# ==================== MJPEG Stream ====================

@router.get("/inference/stream/live")
@router.get("/inference/stream/{session_id}", include_in_schema=False)
async def stream(request: Request, session_id: Optional[str] = "live"):
    """MJPEG HTTP stream — connect to this after stream/start or on canvas load.
    Subscribes a client frame queue, yields frames until client disconnects,
    then unsubscribes cleanly without interrupting other clients.
    """
    if not oak_camera_service._is_running:
        # Auto-start ONLY if a camera row exists in database (cooldown prevents XLink spam)
        last_try = getattr(stream, "_last_auto_start_attempt", 0.0)
        if time.time() - last_try > 10.0:
            stream._last_auto_start_attempt = time.time()
            try:
                from app.core.database import SessionLocal
                db = SessionLocal()
                try:
                    cam = camera_service.get_camera_config(db)
                    if cam:
                        logger.info(f"[STREAM] Auto-starting DB camera ID {cam.id} ({cam.ip_address}) for stream")
                        await oak_camera_service.start(cam)
                finally:
                    db.close()
            except Exception as e:
                logger.warning(f"[STREAM] Auto-start camera failed: {e}")

    if not oak_camera_service._is_running:
        return Response(
            content=b"Camera not started",
            status_code=503,
            media_type="text/plain",
        )

    # Ensure capture threads are active so frames are actively produced
    if not (oak_camera_service._mjpeg_thread and oak_camera_service._mjpeg_thread.is_alive()):
        logger.info("[STREAM] Capture threads not running — starting them now")
        oak_camera_service._start_capture_threads()

    oak_camera_service._is_streaming = True
    client_queue = oak_camera_service.subscribe_stream()

    async def generate():
        frames_sent = 0
        start_time = time.time()

        try:
            while True:
                if frames_sent % 10 == 0:
                    if await request.is_disconnected():
                        logger.info(f"[STREAM] Client disconnected — frames sent: {frames_sent}")
                        break

                if not oak_camera_service._is_streaming:
                    logger.info(f"[STREAM] Stream stopped — ending client stream cleanly (frames sent: {frames_sent})")
                    break

                try:
                    jpeg = await asyncio.wait_for(client_queue.get(), timeout=2.0)
                except asyncio.TimeoutError:
                    if not oak_camera_service._is_running or not oak_camera_service._is_streaming or not oak_camera_service.is_connected:
                        logger.info(f"[STREAM] Camera stopped or disconnected on timeout — ending client stream (frames sent: {frames_sent})")
                        break
                    # If capture threads died while streaming is active, attempt restart ONLY if pipeline & queues are healthy
                    if (
                        oak_camera_service._is_streaming
                        and oak_camera_service._is_running
                        and oak_camera_service.is_connected
                        and oak_camera_service._mjpeg_dai_queue is not None
                        and not (oak_camera_service._mjpeg_thread and oak_camera_service._mjpeg_thread.is_alive())
                    ):
                        logger.info("[STREAM] Attempting to restart capture threads")
                        oak_camera_service._start_capture_threads()
                    continue

                if jpeg is None:
                    logger.info(f"[STREAM] Stream termination sentinel received — ending client stream (frames sent: {frames_sent})")
                    break

                # Discard any buffered backlog frames to guarantee real-time low latency
                while not client_queue.empty():
                    try:
                        nxt = client_queue.get_nowait()
                        if nxt is None:
                            jpeg = None
                            break
                        jpeg = nxt
                    except asyncio.QueueEmpty:
                        break

                if jpeg is None:
                    logger.info(f"[STREAM] Stream termination sentinel received — ending client stream (frames sent: {frames_sent})")
                    break

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + jpeg +
                    b"\r\n"
                )

                frames_sent += 1

                if frames_sent % 150 == 0:
                    elapsed = time.time() - start_time
                    logger.info(
                        f"[STREAM] Frames sent: {frames_sent} | "
                        f"avg FPS: {frames_sent / max(elapsed, 1):.1f}"
                    )

        except (asyncio.CancelledError, GeneratorExit):
            logger.info(f"[STREAM] Client connection closed cleanly — frames sent: {frames_sent}")
        except Exception as e:
            logger.error(f"[STREAM] Generator error: {e}")
        finally:
            elapsed = time.time() - start_time
            logger.info(
                f"[STREAM] Ended — frames sent: {frames_sent} | "
                f"duration: {elapsed:.1f}s | "
                f"avg FPS: {frames_sent / max(elapsed, 1):.1f}"
            )
            oak_camera_service.unsubscribe_stream(client_queue)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "close",
        },
    )


# ==================== Snapshot ====================

@router.get("/snapshot")
async def snapshot():
    """Single JPEG frame — returns latest live frame or fallback to prevent UI errors."""
    # 0. Instant cached JPEG check (no queue pop, zero latency, zero live stream frame stealing)
    if oak_camera_service._latest_jpeg is not None:
        return Response(content=oak_camera_service._latest_jpeg, media_type="image/jpeg")

    # 1. Try from stream queue / buffer
    frame = await oak_camera_service.get_stream_frame(timeout=0.5)
    if frame is not None:
        return Response(content=frame, media_type="image/jpeg")

    # 2. Try latest BGR frame from converter (offloaded to thread executor)
    bgr = oak_camera_service.get_bgr_frame()
    if bgr is not None:
        loop = asyncio.get_running_loop()
        def _enc():
            s, b = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return b.tobytes() if s else None
        buf = await loop.run_in_executor(None, _enc)
        if buf is not None:
            return Response(content=buf, media_type="image/jpeg")

    # 3. If capture threads are alive, wait briefly for frame
    if oak_camera_service._mjpeg_thread and oak_camera_service._mjpeg_thread.is_alive():
        frame = await oak_camera_service.get_stream_frame(timeout=1.0)
        if frame is not None:
            return Response(content=frame, media_type="image/jpeg")

    # 4. Fallback: 1280x720 dark frame to avoid 503 error triggering frontend disconnect
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 50])
    return Response(content=buf.tobytes(), media_type="image/jpeg")


# ==================== Health & Devices ====================

@router.get("/health")
def health():
    return oak_camera_service.health()


@router.get("/devices")
async def get_available_devices():
    """Discover connected Luxonis OAK devices separated cleanly into USB and TCP/IP."""
    devices = []
    loop = asyncio.get_running_loop()
    try:
        def _enum_devices():
            with _depthai_device_enum_lock:
                return dai.Device.getAllAvailableDevices()

        raw_devices = await loop.run_in_executor(None, _enum_devices)
        active_conn = oak_camera_service._active_connection_type
        active_dev_id = oak_camera_service._active_device_id
        active_ident = oak_camera_service._active_identifier
        is_live = bool(oak_camera_service.is_connected and oak_camera_service._is_running)

        for d in raw_devices:
            is_usb, mxid, ip_or_id, display_name = classify_dai_device(d)
            state = str(getattr(d, "state", "") or "")
            conn_type = "usb" if is_usb else "ip"
            state_upper = state.upper()
            raw_name = str(getattr(d, "name", "") or "").strip()

            is_connected_here = bool(
                is_live
                and active_conn == conn_type
                and (
                    (active_ident and ip_or_id == active_ident)
                    or (mxid and active_dev_id and mxid == active_dev_id)
                )
            )
            same_device_active = bool(
                is_live
                and active_conn
                and conn_type != active_conn
                and (
                    (mxid and active_dev_id and mxid == active_dev_id)
                    or (is_usb and active_conn == "ip" and not mxid and ("BOOTED" in state_upper or _is_usb_port_path(raw_name)))
                )
            )
            active_info = None
            if same_device_active or is_connected_here:
                active_info = f"IP ({active_ident})" if active_conn == "ip" else f"USB ({active_dev_id or active_ident or 'USB'})"

            devices.append({
                "mxid": mxid,
                "name": display_name,
                "ip_or_id": ip_or_id,
                "connection_type": conn_type,
                "protocol": "USB" if is_usb else "TCP/IP",
                "state": state,
                "is_usb": is_usb,
                "is_connected_here": is_connected_here,
                "same_device_active": same_device_active,
                "active_connection_type": active_conn if is_live else None,
                "active_connection_info": active_info,
            })
    except Exception as e:
        logger.warning(f"[DEVICES] Failed to enumerate DepthAI devices: {e}")
    return devices


# ==================== Camera Controls ====================

class CameraControlsRequest(BaseModel):
    camera_id: Optional[int] = None
    control_mode: Optional[str] = None
    exposure: Optional[float] = None
    gain: Optional[float] = None
    focus: Optional[int] = None
    brightness: Optional[int] = None
    contrast: Optional[int] = None
    auto_focus: Optional[bool] = None
    autoFocus: Optional[bool] = None
    auto_exposure: Optional[bool] = None
    autoExposure: Optional[bool] = None
    reset: Optional[bool] = None
    save_to_db: Optional[bool] = None


@router.post("/controls/save")
def save_camera_controls(body: Optional[CameraControlsRequest] = Body(default=None)):
    """Save current (or explicitly provided) camera control settings to SQLite DB.
    Blocked while recording is active so settings cannot vary mid-recording.
    """
    if oak_camera_service.is_recording_active():
        raise HTTPException(
            status_code=409,
            detail="Camera controls are locked while recording is active",
        )
    try:
        af = None
        ae = None
        if body is not None:
            af = body.auto_focus if body.auto_focus is not None else body.autoFocus
            ae = body.auto_exposure if body.auto_exposure is not None else body.autoExposure

        result = oak_camera_service.save_current_controls_to_db(
            camera_id=body.camera_id if body else None,
            control_mode=body.control_mode if body else None,
            exposure=body.exposure if body else None,
            gain=body.gain if body else None,
            focus=body.focus if body else None,
            brightness=body.brightness if body else None,
            contrast=body.contrast if body else None,
            auto_exposure=ae,
            auto_focus=af,
        )
        if result.get("locked"):
            raise HTTPException(status_code=409, detail=result.get("message", "Locked while recording"))
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result.get("message", "Failed to save controls"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/controls/save: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Save camera controls failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to save controls: {e}")


@router.post("/controls/reset")
def reset_camera_controls():
    """Real Camera Hardware Reset — restores calibrated steady stream defaults.
    Blocked while recording is active.
    """
    if oak_camera_service.is_recording_active():
        raise HTTPException(
            status_code=409,
            detail="Camera controls are locked while recording is active",
        )
    try:
        result = oak_camera_service.reset_controls()
        if result.get("locked"):
            raise HTTPException(status_code=409, detail=result.get("message", "Locked while recording"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/controls/reset: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Camera controls reset failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to reset controls: {e}")


@router.post("/controls")
def update_controls(
    body: Optional[CameraControlsRequest] = Body(default=None),
    exposure: float | None = None,
    gain: float | None = None,
    focus: int | None = None,
    brightness: int | None = None,
    contrast: int | None = None,
    auto_focus: bool | None = None,
    auto_exposure: bool | None = None,
    reset: bool | None = None,
    control_mode: str | None = None,
):
    if oak_camera_service.is_recording_active():
        raise HTTPException(
            status_code=409,
            detail="Camera controls are locked while recording is active",
        )
    try:
        is_reset = (body.reset if body and body.reset is not None else reset)
        if is_reset:
            result = oak_camera_service.reset_controls()
            if result.get("locked"):
                raise HTTPException(status_code=409, detail=result.get("message", "Locked while recording"))
            return result

        exp = body.exposure if body and body.exposure is not None else exposure
        g = body.gain if body and body.gain is not None else gain
        f = body.focus if body and body.focus is not None else focus
        b = body.brightness if body and body.brightness is not None else brightness
        c = body.contrast if body and body.contrast is not None else contrast
        af = (body.auto_focus if body and body.auto_focus is not None else (body.autoFocus if body and body.autoFocus is not None else auto_focus))
        ae = (body.auto_exposure if body and body.auto_exposure is not None else (body.autoExposure if body and body.autoExposure is not None else auto_exposure))
        mode = body.control_mode if body and body.control_mode is not None else control_mode

        if body and body.save_to_db:
            result = oak_camera_service.save_current_controls_to_db(
                camera_id=body.camera_id,
                control_mode=mode,
                exposure=exp,
                gain=g,
                focus=f,
                brightness=b,
                contrast=c,
                auto_exposure=ae,
                auto_focus=af,
            )
            if result.get("locked"):
                raise HTTPException(status_code=409, detail=result.get("message", "Locked while recording"))
            return result

        result = oak_camera_service.update_controls(
            exposure=exp,
            gain=g,
            focus=f,
            brightness=b,
            contrast=c,
            auto_focus=af,
            auto_exposure=ae,
            reset=is_reset,
            control_mode=mode,
        )
        if result.get("locked"):
            raise HTTPException(status_code=409, detail=result.get("message", "Locked while recording"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/controls: {e}", exc_info=True)
        realtime_log_service.add_log("camera", "CRASH", f"Camera controls update failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to update controls: {e}")


# ==================== Inference ====================

class InferenceStartBody(BaseModel):
    offline: bool = False
    videoPath: Optional[str] = None   # absolute path to a single video file
    folderPath: Optional[str] = None  # absolute path to a folder of videos
    videoId: Optional[str] = None     # legacy field — treated as videoPath if videoPath is absent
    model_name: Optional[str] = None  # SOP model for camera sequence verification
    save_results: Optional[bool] = None  # override DB save preference for this run
    continuous: bool = True           # multi-sequence continuous live inspection (sop_sequence 1.0.20)


@router.post("/inference/start/{session_id}")
async def start_inference(session_id: str, body: InferenceStartBody = InferenceStartBody()):
    try:
        # If camera device is not running and offline is False, auto-start ONLY if DB has a configured camera
        if not body.offline and not oak_camera_service._is_running:
            from app.core.database import SessionLocal
            from app.services import camera_service
            db = SessionLocal()
            cam = None
            try:
                cam = camera_service.get_camera_config(db)
            finally:
                db.close()
            if not cam or not cam.ip_address:
                raise HTTPException(
                    status_code=400,
                    detail="No camera configured in database. Please add and connect a camera in Camera Settings.",
                )
            logger.info(f"[INFERENCE] Starting configured DB camera before inference (id={cam.id}, ip={cam.ip_address})")
            start_res = await oak_camera_service.start(cam)
            if isinstance(start_res, dict) and start_res.get("status") == "error":
                raise HTTPException(status_code=400, detail=start_res.get("message", "Camera connection failed"))

        loop = asyncio.get_running_loop()
        # Resolve legacy videoId field as videoPath so old frontend builds still work
        resolved_video_path = body.videoPath or body.videoId or None
        result = await asyncio.to_thread(
            oak_camera_service.start_inference,
            session_id, loop,
            offline=body.offline,
            video_path=resolved_video_path,
            folder_path=body.folderPath,
            model_name=body.model_name,
            save_results=body.save_results,
            continuous=body.continuous,
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/inference/start/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("inference", "CRASH", f"Inference start failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to start inference: {e}")


@router.post("/inference/stop")
def stop_inference():
    try:
        result = oak_camera_service.stop_inference()
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] POST /oak/inference/stop: {e}", exc_info=True)
        realtime_log_service.add_log("inference", "CRASH", f"Inference stop failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to stop inference: {e}")



@router.get("/inference/status/{session_id}")
async def get_camera_inference_status(session_id: str):
    try:
        from app.services.inference.camera_inference_service import get_session_status
        status = get_session_status(session_id)
        if not status:
            return {"status": "idle", "session_id": session_id}
        return status
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[API ERROR] GET /oak/inference/status/{session_id}: {e}", exc_info=True)
        realtime_log_service.add_log("inference", "CRASH", f"Get inference status failed: {e}", "error")
        raise HTTPException(status_code=500, detail=f"Failed to get inference status: {e}")


@router.websocket("/inference/ws/{session_id}")
async def inference_ws(websocket: WebSocket, session_id: str):
    """WebSocket that streams inference results to the UI.
    UI handles the MJPEG stream separately — this only sends JSON results.
    """
    await websocket.accept()
    logger.info(f"[INFERENCE WS] ✅ Client connected — session: {session_id}")
    logger.info(f"[INFERENCE WS] Waiting for inference results — inference_running: {oak_camera_service._inference_thread is not None and oak_camera_service._inference_thread.is_alive()}")

    results_sent = 0
    sub_queue = oak_camera_service.subscribe_inference_ws()
    if sub_queue is None:
        logger.info(f"[INFERENCE WS] Inference not active — closing session: {session_id}")
        try:
            await websocket.close()
        except Exception:
            pass
        return

    recv_task: asyncio.Task | None = asyncio.create_task(websocket.receive())
    get_task: asyncio.Task | None = None

    try:
        while True:
            if get_task is None:
                get_task = asyncio.create_task(sub_queue.get())

            done_tasks, _ = await asyncio.wait(
                [get_task, recv_task],
                timeout=1.0,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if recv_task in done_tasks:
                try:
                    msg = recv_task.result()
                except WebSocketDisconnect:
                    logger.info(f"[INFERENCE WS] Client disconnected — session: {session_id} | total sent: {results_sent}")
                    break
                if msg.get("type") == "websocket.disconnect":
                    logger.info(f"[INFERENCE WS] Client disconnected — session: {session_id} | total sent: {results_sent}")
                    break
                recv_task = asyncio.create_task(websocket.receive())

            if get_task not in done_tasks:
                if not oak_camera_service._inference_ws_active and sub_queue.empty():
                    logger.info(f"[INFERENCE WS] Inference stopped — closing")
                    break
                continue

            result = get_task.result()
            get_task = None
            results_sent += 1

            # Terminal result — send it, then close cleanly
            if result.get("done"):
                logger.info(f"[INFERENCE WS] Terminal result received (status={result.get('status')}) — closing")
                await websocket.send_json(result)
                break

            if not result.get("sequence_history_sync"):
                logger.info(
                    f"[INFERENCE WS] #{results_sent} → status={result.get('status')} | "
                    f"record={result.get('record')} | "
                    f"detections={len(result.get('detections', []))} | "
                    f"fps={result.get('metrics', {}).get('fps', '?')} | "
                    f"gpu={result.get('metrics', {}).get('gpu_pct', '?')}% | "
                    f"latency={result.get('metrics', {}).get('latency_ms', '?')}ms"
                )

            ws_result = dict(result)
            frame_bytes: bytes | None = None
            if "_raw_frame" in ws_result:
                frame = ws_result.pop("_raw_frame")
                loop = asyncio.get_running_loop()
                def _encode() -> bytes | None:
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    return buf.tobytes() if ok else None
                frame_bytes = await loop.run_in_executor(None, _encode)
                if frame_bytes is not None:
                    ws_result["has_binary_frame"] = True

            await websocket.send_json(ws_result)
            if frame_bytes is not None:
                await websocket.send_bytes(frame_bytes)

    except WebSocketDisconnect:
        logger.info(f"[INFERENCE WS] Client disconnected — session: {session_id} | total sent: {results_sent}")
    except Exception as e:
        logger.error(f"[INFERENCE WS] Error: {e}", exc_info=True)
    finally:
        for t in (get_task, recv_task):
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, WebSocketDisconnect, Exception):
                    pass
        oak_camera_service.unsubscribe_inference_ws(sub_queue)
        logger.info(f"[INFERENCE WS] Closed — session: {session_id}")
        if websocket.client_state != WebSocketState.DISCONNECTED:
            try:
                await websocket.close()
            except (WebSocketDisconnect, RuntimeError, Exception):
                pass