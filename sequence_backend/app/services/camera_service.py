# app/services/camera_service.py

import ipaddress
from sqlalchemy.orm import Session
from fastapi import HTTPException

from app.models.camera_model import Camera


from app.schemas.camera_schema import CameraCreate, CameraUpdate
from app.schemas.basic_config_schema import BasicConfigUpdate

from app.core.logger import setup_logger
from app.services.realtime_log_service import realtime_log_service

logger = setup_logger("camera-service")


# =========================================================
# CAMERA CRUD
# =========================================================

def _infer_connection_type(ip_address: str | None, explicit: str | None = None) -> str:
    if explicit in ("usb", "ip"):
        return explicit
    val = (ip_address or "").strip()
    if not val or val.lower() in {"usb", "auto"}:
        return "usb"
    try:
        ipaddress.ip_address(val)
        return "ip"
    except ValueError:
        pass
    if "." in val or ":" in val:
        return "ip"
    return "usb"


def create_camera(db: Session, data: CameraCreate):
    try:
        logger.info("[CREATE_CAMERA] Called")

        camera = Camera(**data.model_dump())
        camera.connection_type = _infer_connection_type(
            camera.ip_address, getattr(data, "connection_type", None)
        )

        # Single active camera rule: creating an enabled camera clears previous active flag
        if camera.is_enabled:
            db.query(Camera).update({"is_enabled": False})

        # Apply control mode rules
        if camera.control_mode == "auto":
            camera.exposure = 16.0
            camera.gain = 400.0
            camera.focus = 120
            camera.brightness = 0
            camera.contrast = 50
            camera.auto_exposure = False
            camera.auto_focus = False
        else:
            if camera.focus is None or camera.focus < 0:
                camera.focus = 120
            camera.auto_exposure = False
            camera.auto_focus = False

        db.add(camera)
        db.commit()
        db.refresh(camera)

        logger.info(f"[CREATE_CAMERA] Created camera ID: {camera.id}")
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera created: {camera.name}",
            "success"
        )
        return camera
    
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[CREATE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Failed to create camera: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to create camera: {e}")


def update_camera_partial(db: Session, camera_id: int, data: CameraUpdate):
    try:
        logger.info(f"[UPDATE_CAMERA] Called with ID: {camera_id}")

        camera = db.query(Camera).filter(Camera.id == camera_id).first()

        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

        update_data = data.model_dump(exclude_unset=True)

        # Prevent camera control modifications while a recording is active
        control_keys = {
            "control_mode", "exposure", "gain", "focus",
            "brightness", "contrast", "auto_exposure", "auto_focus",
        }
        if any(k in update_data for k in control_keys):
            from app.services.oak_camera_service import oak_camera_service
            if oak_camera_service.is_recording_active():
                raise HTTPException(
                    status_code=409,
                    detail="Camera controls are locked while recording is active",
                )

        for key, value in update_data.items():
            setattr(camera, key, value)

        if "ip_address" in update_data or "connection_type" in update_data or not camera.connection_type:
            camera.connection_type = _infer_connection_type(
                camera.ip_address,
                update_data.get("connection_type") if "connection_type" in update_data else camera.connection_type,
            )

        if update_data.get("is_enabled") is True:
            db.query(Camera).filter(Camera.id != camera_id).update({"is_enabled": False})

        # Apply control mode AFTER update
        if camera.control_mode == "auto":
            camera.exposure = 16.0
            camera.gain = 400.0
            camera.focus = 120
            camera.brightness = 0
            camera.contrast = 50
            camera.auto_exposure = False
            camera.auto_focus = False
        elif camera.control_mode == "manual":
            if camera.focus is None or camera.focus < 0:
                camera.focus = 120
            camera.auto_exposure = False
            camera.auto_focus = False
        elif camera.exposure is not None or camera.gain is not None or camera.focus is not None:
            camera.control_mode = "manual"
            if camera.focus is None or camera.focus < 0:
                camera.focus = 120
            if camera.auto_exposure is None:
                camera.auto_exposure = False
            if camera.auto_focus is None:
                camera.auto_focus = False

        db.commit()
        db.refresh(camera)

        # Sync runtime controls to physical OAK camera if pipeline is currently active
        try:
            from app.services.oak_camera_service import oak_camera_service
            if oak_camera_service.is_running and not oak_camera_service.is_recording_active():
                if camera.control_mode == "auto":
                    oak_camera_service.reset_controls()
                else:
                    oak_camera_service.update_controls(
                        exposure=camera.exposure,
                        gain=camera.gain,
                        focus=camera.focus,
                        brightness=camera.brightness,
                        contrast=camera.contrast,
                        auto_focus=camera.auto_focus,
                        auto_exposure=camera.auto_exposure,
                        control_mode=camera.control_mode,
                    )
        except Exception as sync_err:
            logger.debug(f"[UPDATE_CAMERA] Dynamic control sync skipped: {sync_err}")

        logger.info("[UPDATE_CAMERA] Success")
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera updated: ID {camera_id}",
            "success"
        )
        return camera

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[UPDATE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Update camera failed: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to update camera: {e}")

def set_active_camera(db: Session, camera_id: int, hardware_id: str | None = None):
    """Mark one camera as active (is_enabled=True) and disable all others."""
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    db.query(Camera).filter(Camera.id != camera_id).update({"is_enabled": False})
    camera.is_enabled = True
    hw = (hardware_id or "").strip()
    if hw and camera.hardware_id != hw:
        camera.hardware_id = hw
    db.commit()
    db.refresh(camera)
    return camera


def enable_camera(db: Session, camera_id: int):
    try:
        camera = set_active_camera(db, camera_id)
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera enabled: ID {camera_id}",
            "success"
        )
        return camera

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[ENABLE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Enable failed - ID {camera_id}: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to enable camera: {e}")


def disable_camera(db: Session, camera_id: int):
    try:
        camera = db.query(Camera).filter(Camera.id == camera_id).first()
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

        camera.is_enabled = False
        db.commit()
        db.refresh(camera)
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera disabled: ID {camera_id}",
            "success"
        )
        return camera

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[DISABLE_CAMERA] Failed error: {e}", exc_info=True)
        realtime_log_service.add_log(
            "camera",
            "ERROR",
            f"Disable failed - ID {camera_id}: {e}",
            "error"
        )
        raise HTTPException(status_code=500, detail=f"Failed to disable camera: {e}")


def delete_camera(db: Session, camera_id: int):
    try:
        camera = db.query(Camera).filter(Camera.id == camera_id).first()
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")

        # Stop hardware & stream ONLY if the deleted camera is currently active
        try:
            from app.services.oak_camera_service import oak_camera_service
            active_id = getattr(oak_camera_service, "_active_camera_id", None)
            is_active_hw = (
                active_id == camera_id
                or (active_id is None and camera.is_enabled and (oak_camera_service.is_connected or oak_camera_service._is_running))
            )
            if is_active_hw:
                logger.info(f"[DELETE_CAMERA] Stopping active camera ID {camera_id} hardware & stream")
                oak_camera_service.stop_sync()
        except Exception as stop_err:
            logger.warning(f"[DELETE_CAMERA] Error stopping camera hardware: {stop_err}")

        db.delete(camera)
        db.commit()
        realtime_log_service.add_log(
            "camera",
            "CAMERA",
            f"Camera deleted: ID {camera_id}",
            "success"
        )
        return {"status": "success", "message": f"Camera {camera_id} deleted"}
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[DELETE_CAMERA] Failed error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def get_cameras(db: Session):
    return db.query(Camera).all()


def get_camera_config(db: Session):
    # 1. Prefer real enabled hardware cameras (exclude mock 127.0.0.1)
    real_cam = (
        db.query(Camera)
        .filter(
            Camera.ip_address.isnot(None),
            Camera.ip_address != "127.0.0.1",
            Camera.is_enabled == True,
        )
        .order_by(Camera.id.desc())
        .first()
    )
    if real_cam:
        return real_cam

    # 2. Fallback to any enabled camera
    enabled_cam = (
        db.query(Camera)
        .filter(Camera.is_enabled == True)
        .order_by(Camera.id.desc())
        .first()
    )
    if enabled_cam:
        return enabled_cam

    # 3. Fallback to newest camera
    return db.query(Camera).order_by(Camera.id.desc()).first()


def get_inference_config(db: Session):
    return {"mode": "production"}


def update_inference_mode(db: Session, mode: str):
    return {"message": "Inference mode updated", "mode": mode}

def update_basic_config(db: Session, data: BasicConfigUpdate):
    logger.info("[UPDATE_BASIC_CONFIG] Started")
    realtime_log_service.add_log(
        "system",
        "CONFIG",
        "Updating system configuration",
        "info"
    )

    try:
        # =========================================================
        # CAMERA
        # =========================================================
        camera = db.query(Camera).first()

        if not camera:
            logger.info("[CONFIG] Creating Camera")

            if not data.camera or not data.camera.name:
                raise HTTPException(status_code=400, detail="Camera name is required")

            camera_data = data.camera.model_dump(exclude_unset=True)
            camera = Camera(**camera_data)
            db.add(camera)

        else:
            if data.camera:
                logger.info("[CONFIG] Updating Camera")

                cam_data = data.camera.model_dump(exclude_unset=True)
                for key, value in cam_data.items():
                    setattr(camera, key, value)

        # Apply control mode AFTER update/create
        if camera.control_mode == "auto":
            camera.exposure = 16.0
            camera.gain = 400.0
            camera.focus = 120
            camera.brightness = 0
            camera.contrast = 50
            camera.auto_exposure = False
            camera.auto_focus = False
        elif camera.control_mode == "manual":
            if camera.focus is None or camera.focus < 0:
                camera.focus = 120
            camera.auto_exposure = False
            camera.auto_focus = False

        # =========================================================
        # TRAINING
        # =========================================================
        

        # =========================================================
        # INFERENCE
        # =========================================================
        

        db.commit()

        logger.info("[UPDATE_BASIC_CONFIG] Success")
        realtime_log_service.add_log(
            "system",
            "CONFIG",
            "Configuration updated successfully",
            "success"
        )

        return {
            "message": "Config updated successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"[UPDATE_BASIC_CONFIG ERROR] {e}", exc_info=True)
        realtime_log_service.add_log(
            "system",
            "ERROR",
            "Configuration update failed",
            "error"
        )
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# GET CONFIG
# =========================================================

def get_basic_config(db: Session):
    logger.info("[GET_BASIC_CONFIG] Fetching configs")
    realtime_log_service.add_log(
        "system",
        "CONFIG",
        "Fetching configuration",
        "info"
    )

    camera = db.query(Camera).first()
    

    return {
        "camera": camera,
        
        "inference": {"mode": "production"}
    }