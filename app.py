"""
WomenSafetyAI — Main Application
====================================
FastAPI server with WebSocket video detection, SSE audio events,
REST API for incidents/users/settings, and static file serving.
"""

import os
import sys
import json
import base64
import logging
import asyncio
import time
import uuid
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Optional

try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np
import uvicorn
from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect, Request,
    HTTPException, UploadFile, File, Form, Depends,
)
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

import config
from database import init_database, get_session, User, Incident, Evidence, AlertSettings
from alerts.alert_manager import trigger_alerts, send_email_alert, send_sms_alert
from auth.auth_manager import hash_password, verify_password, create_token, decode_token

# Lazy imports for detection modules (depend on torch/ultralytics)
VideoDetector = None
AudioDetector = None
compute_threat_score = None
should_trigger_alert = None

def _load_detection_modules():
    global VideoDetector, AudioDetector, compute_threat_score, should_trigger_alert
    if VideoDetector is not None:
        return True
    try:
        from detection.video_detector import VideoDetector as _VD
        from detection.audio_detector import AudioDetector as _AD
        from detection.threat_engine import compute_threat_score as _cts, should_trigger_alert as _sta
        VideoDetector = _VD
        AudioDetector = _AD
        compute_threat_score = _cts
        should_trigger_alert = _sta
        return True
    except Exception as e:
        logging.getLogger("WomenSafetyAI").warning("Detection modules unavailable: %s", e)
        return False

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("WomenSafetyAI")

# ── Global state ─────────────────────────────────────────────────────────────
video_detector = None
audio_detector = None
last_alert_time = None
user_gps = {"lat": None, "lng": None, "name": None}

# Dummy detection module for when YOLO/torch unavailable
class _DummyAudioDetector:
    is_running = False
    def start(self): raise RuntimeError("Detection modules not available (torch DLL error). Install VC++ Redistributable.")
    def stop(self): pass
    def get_event_nowait(self): return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    global video_detector, audio_detector
    init_database()

    if _load_detection_modules():
        video_detector = VideoDetector()
        video_detector.initialise()
        audio_detector = AudioDetector()
        logger.info("Detection modules loaded successfully")
    else:
        logger.warning("Detection modules unavailable — dashboard-only mode")
        audio_detector = _DummyAudioDetector()

    logger.info("=== WomenSafetyAI server started ===")
    logger.info("Open http://localhost:%s in your browser", config.SERVER_PORT)
    yield
    if audio_detector:
        audio_detector.stop()
    if video_detector and hasattr(video_detector, 'release'):
        video_detector.release()
    logger.info("=== DeepSafe server stopped ===")


app = FastAPI(
    title="DeepSafe Safety & Tracking System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files ─────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")


# ═══════════════════════════════════════════════════════════════════════════════
#  AUTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

def get_current_user(request: Request) -> Optional[dict]:
    """Extract & decode JWT from Authorization header."""
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return decode_token(auth[7:])
    return None


@app.post("/api/auth/register")
async def register(request: Request):
    data = await request.json()
    name     = data.get("name", "").strip()
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "")
    phone    = data.get("phone", "").strip()
    emergency_name  = data.get("emergency_contact_name", "").strip()
    emergency_phone = data.get("emergency_contact_phone", "").strip()

    if not name or not email or not password:
        raise HTTPException(400, "Name, email, and password are required.")
    if len(password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters.")

    session = get_session()
    try:
        existing = session.query(User).filter_by(email=email).first()
        if existing:
            raise HTTPException(409, "Email already registered.")

        user = User(
            name=name,
            email=email,
            password_hash=hash_password(password),
            phone=phone,
            emergency_contact_name=emergency_name,
            emergency_contact_phone=emergency_phone,
        )
        session.add(user)
        session.commit()
        session.refresh(user)

        token = create_token(user.id, user.email, user.role, user.name)
        return {"message": "Registration successful", "token": token, "user": user.to_dict()}
    finally:
        session.close()


@app.post("/api/auth/login")
async def login(request: Request):
    data = await request.json()
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not email or not password:
        raise HTTPException(400, "Email and password required.")

    session = get_session()
    try:
        user = session.query(User).filter_by(email=email).first()
        if not user or not verify_password(password, user.password_hash):
            raise HTTPException(401, "Invalid email or password.")

        user.last_login = datetime.now()
        session.commit()

        token = create_token(user.id, user.email, user.role, user.name)
        return {"message": "Login successful", "token": token, "user": user.to_dict()}
    finally:
        session.close()


@app.get("/api/auth/me")
async def get_me(request: Request):
    payload = get_current_user(request)
    if not payload:
        raise HTTPException(401, "Not authenticated")
    session = get_session()
    try:
        user = session.query(User).filter_by(id=payload["sub"]).first()
        if not user:
            raise HTTPException(404, "User not found")
        return user.to_dict()
    finally:
        session.close()


@app.put("/api/auth/profile")
async def update_profile(request: Request):
    payload = get_current_user(request)
    if not payload:
        raise HTTPException(401, "Not authenticated")
    data = await request.json()
    session = get_session()
    try:
        user = session.query(User).filter_by(id=payload["sub"]).first()
        if not user:
            raise HTTPException(404, "User not found")
        for field in ["name", "phone", "emergency_contact_name", "emergency_contact_phone"]:
            if field in data:
                setattr(user, field, data[field])
        session.commit()
        return {"message": "Profile updated", "user": user.to_dict()}
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  GPS LOCATION
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/api/location")
async def update_location(request: Request):
    """Receive GPS coordinates from browser Geolocation API."""
    data = await request.json()
    user_gps["lat"]  = data.get("latitude")
    user_gps["lng"]  = data.get("longitude")
    user_gps["name"] = data.get("name", "")
    return {"message": "Location updated", "location": user_gps}


# ═══════════════════════════════════════════════════════════════════════════════
#  WEBSOCKET — LIVE VIDEO DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

@app.websocket("/ws/video")
async def ws_video(ws: WebSocket):
    """
    Bidirectional WebSocket for live video detection.
    Client sends base64-encoded JPEG frames; server responds with detection JSON.
    """
    global last_alert_time
    await ws.accept()
    logger.info("WebSocket video connected")

    try:
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
                img_b64 = data.get("frame", "")
                if not img_b64:
                    continue

                # Decode base64 → numpy
                if "," in img_b64:
                    img_b64 = img_b64.split(",")[1]
                img_bytes = base64.b64decode(img_b64)
                nparr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                # Run detection pipeline in separate thread to prevent blocking async loop
                result = await asyncio.to_thread(video_detector.process_frame, frame)

                # Grab latest audio event (if available)
                audio_event = audio_detector.get_event_nowait()

                # Compute threat score
                threat = compute_threat_score(
                    video_result=result,
                    audio_result=audio_event if audio_event and audio_event.get("type") == "detection" else None,
                )

                # Encode annotated frame back to base64
                annotated = result.pop("annotated_frame", frame)
                _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                annotated_b64 = base64.b64encode(buffer).decode("utf-8")

                # Build response
                response = {
                    "type":         "detection",
                    "frame":        annotated_b64,
                    "persons":      result["persons"],
                    "threat_level": threat["threat_level"],
                    "threat_score": threat["threat_score"],
                    "threat_type":  threat["threat_type"],
                    "evidence":     threat["evidence"],
                    "breakdown":    threat["breakdown"],
                    "gesture":      result.get("gesture", {}),
                    "action":       result.get("action", {}),
                    "posture":      result.get("posture", {}),
                    "scene":        result.get("scene", {}),
                    "motion":       result.get("motion", 0.0),
                    "detections":   result.get("detections", []),
                    "timestamp":    datetime.now().isoformat(),
                }

                # Audio transcript/detection piggybacking
                if audio_event:
                    response["audio_event"] = audio_event

                await ws.send_text(json.dumps(response))

                # Trigger alert if needed
                if should_trigger_alert(threat, last_alert_time):
                    last_alert_time = datetime.now()
                    await _handle_alert(result, threat, annotated)

            except json.JSONDecodeError:
                pass
            except Exception as exc:
                logger.error("WS frame error: %s", exc)

    except (WebSocketDisconnect, RuntimeError) as e:
        logger.info(f"WebSocket video disconnected: {e}")


@app.websocket("/ws/ipcam")
async def ws_ipcam(ws: WebSocket):
    """
    WebSocket for IP Camera Live Streaming + AI Detection.
    Client sends {"action": "start", "url": "http://IP:PORT/video"}.
    Server reads frames, runs AI pipeline, and pushes base64 back to client.
    """
    global last_alert_time
    await ws.accept()
    logger.info("WebSocket IPCam connected")
    cap = None
    running = False

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            action = data.get("action")
            
            if action == "start":
                url = data.get("url")
                if not url:
                    await ws.send_text(json.dumps({"error": "No URL provided"}))
                    continue
                
                logger.info("Starting IP Camera stream from: %s", url)
                cap = cv2.VideoCapture(url)
                if not cap.isOpened():
                    await ws.send_text(json.dumps({"error": "Failed to connect to IP Camera"}))
                    cap = None
                    continue
                
                # Critical for IP Cameras: prevent buffering old frames to remove lag
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                running = True
                await ws.send_text(json.dumps({"status": "connected"}))
                
                # Stream loop
                while running:
                    # Flush buffer by grabbing multiple times and retrieving latest
                    for _ in range(3):
                        cap.grab()
                    ret, frame = cap.retrieve()
                    
                    if not ret or frame is None:
                        await ws.send_text(json.dumps({"error": "IP Camera stream lost"}))
                        break
                    
                    # Run detection pipeline in separate thread
                    result = await asyncio.to_thread(video_detector.process_frame, frame)
                    audio_event = audio_detector.get_event_nowait()
                    threat = compute_threat_score(
                        video_result=result,
                        audio_result=audio_event if audio_event and audio_event.get("type") == "detection" else None,
                    )

                    annotated = result.pop("annotated_frame", frame)
                    # Resize to avoid massive payload from HD phones
                    annotated = cv2.resize(annotated, (640, 480))
                    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 60])
                    annotated_b64 = base64.b64encode(buffer).decode("utf-8")

                    response = {
                        "type":         "detection",
                        "frame":        annotated_b64,
                        "persons":      result["persons"],
                        "threat_level": threat["threat_level"],
                        "threat_score": threat["threat_score"],
                        "threat_type":  threat["threat_type"],
                        "evidence":     threat["evidence"],
                        "breakdown":    threat["breakdown"],
                        "gesture":      result.get("gesture", {}),
                        "action":       result.get("action", {}),
                        "posture":      result.get("posture", {}),
                        "scene":        result.get("scene", {}),
                        "motion":       result.get("motion", 0.0),
                        "detections":   result.get("detections", []),
                        "timestamp":    datetime.now().isoformat(),
                    }
                    if audio_event:
                        response["audio_event"] = audio_event

                    try:
                        await ws.send_text(json.dumps(response))
                        # Small sleep to limit frame rate (~10-15 fps max) and save CPU
                        await asyncio.sleep(0.05)
                    except WebSocketDisconnect:
                        running = False
                        break

                    # Trigger alert if needed
                    if should_trigger_alert(threat, last_alert_time):
                        last_alert_time = datetime.now()
                        asyncio.create_task(_handle_alert(result, threat, annotated))
                        
            elif action == "stop":
                running = False
                if cap:
                    cap.release()
                    cap = None
                await ws.send_text(json.dumps({"status": "stopped"}))
                
    except WebSocketDisconnect:
        logger.info("WebSocket IPCam disconnected")
    except Exception as exc:
        logger.error("IPCam error: %s", exc)
    finally:
        running = False
        if cap:
            cap.release()


async def _handle_alert(result: dict, threat: dict, frame: np.ndarray):
    """Save incident, evidence snapshot, and dispatch alerts."""
    global last_alert_time
    session = get_session()
    try:
        ts = datetime.now()
        fname = f"incident_{ts.strftime('%Y%m%d_%H%M%S%f')}.jpg"
        img_path = os.path.join(config.INCIDENT_DIR, fname)
        cv2.imwrite(img_path, frame)

        incident = Incident(
            timestamp=ts,
            threat_level=threat["threat_level"],
            confidence=threat["threat_score"],
            threat_type=threat["threat_type"],
            location_lat=user_gps.get("lat"),
            location_lng=user_gps.get("lng"),
            location_name=user_gps.get("name"),
            video_confidence=threat["breakdown"].get("video", 0),
            audio_confidence=threat["breakdown"].get("audio", 0),
            action_confidence=threat["breakdown"].get("action", 0),
            detected_action=result.get("action", {}).get("action"),
            description="; ".join(threat.get("evidence", [])),
            image_path=f"/static/incidents/{fname}",
        )
        session.add(incident)
        session.commit()

        # Evidence record
        evidence = Evidence(
            incident_id=incident.id,
            file_type="image",
            file_path=img_path,
            file_size=os.path.getsize(img_path) if os.path.exists(img_path) else 0,
            mime_type="image/jpeg",
        )
        session.add(evidence)

        # Dispatch alerts
        alert_settings = AlertSettings.get(session)
        incident_data = {
            "timestamp":    ts.strftime("%Y-%m-%d %H:%M:%S"),
            "confidence":   threat["threat_score"],
            "threat_level": threat["threat_level"],
            "threat_type":  threat["threat_type"],
            "description":  incident.description,
            "location":     {"lat": user_gps.get("lat", 0), "lng": user_gps.get("lng", 0),
                           "city": user_gps.get("name", ""), "region": ""},
        }

        e_sent, s_sent = False, False
        if alert_settings.email_enabled:
            e_sent = send_email_alert(incident_data, img_path, alert_settings)
        if alert_settings.sms_enabled:
            s_sent = send_sms_alert(incident_data, alert_settings)

        incident.email_sent = e_sent
        incident.sms_sent   = s_sent
        session.commit()

        logger.info("ALERT SAVED: %s (score=%.2f)", threat["threat_level"], threat["threat_score"])
    except Exception as exc:
        logger.error("Alert handling error: %s", exc)
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  AUDIO CONTROL
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/api/audio/start")
async def start_audio():
    try:
        audio_detector.start()
        return {"message": "Audio detector started", "status": "running"}
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.post("/api/audio/stop")
async def stop_audio():
    audio_detector.stop()
    return {"message": "Audio detector stopped", "status": "stopped"}


@app.get("/api/audio/status")
async def audio_status():
    return {"running": audio_detector.is_running}


@app.get("/api/audio/events")
async def audio_events_sse():
    """SSE stream of audio events (transcripts + detections)."""
    async def event_generator():
        while True:
            event = audio_detector.get_event_nowait()
            if event:
                yield f"data: {json.dumps(event)}\n\n"
            else:
                await asyncio.sleep(0.3)
    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ═══════════════════════════════════════════════════════════════════════════════
#  INCIDENTS API
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/incidents")
async def list_incidents(limit: int = 50, offset: int = 0, status: str = None):
    session = get_session()
    try:
        q = session.query(Incident).order_by(Incident.timestamp.desc())
        if status:
            q = q.filter(Incident.status == status)
        total = q.count()
        incidents = q.offset(offset).limit(limit).all()
        return {
            "total": total,
            "incidents": [i.to_dict() for i in incidents],
        }
    finally:
        session.close()


@app.get("/api/incidents/{incident_id}")
async def get_incident(incident_id: str):
    session = get_session()
    try:
        inc = session.query(Incident).filter_by(id=incident_id).first()
        if not inc:
            raise HTTPException(404, "Incident not found")
        evd = session.query(Evidence).filter_by(incident_id=incident_id).all()
        result = inc.to_dict()
        result["evidence"] = [e.to_dict() for e in evd]
        return result
    finally:
        session.close()


@app.put("/api/incidents/{incident_id}/resolve")
async def resolve_incident(incident_id: str, request: Request):
    data = await request.json()
    session = get_session()
    try:
        inc = session.query(Incident).filter_by(id=incident_id).first()
        if not inc:
            raise HTTPException(404, "Incident not found")
        inc.status = "RESOLVED"
        inc.resolved_at = datetime.now()
        inc.notes = data.get("notes", "")
        session.commit()
        return {"message": "Incident resolved", "incident": inc.to_dict()}
    finally:
        session.close()


@app.delete("/api/incidents/{incident_id}")
async def delete_incident(incident_id: str):
    session = get_session()
    try:
        inc = session.query(Incident).filter_by(id=incident_id).first()
        if not inc:
            raise HTTPException(404, "Incident not found")
        
        # Optionally delete associated evidence files from disk
        evidence_records = session.query(Evidence).filter_by(incident_id=incident_id).all()
        for ev in evidence_records:
            if ev.file_path and os.path.exists(ev.file_path):
                try:
                    os.remove(ev.file_path)
                except Exception as e:
                    logger.warning(f"Failed to delete evidence file {ev.file_path}: {e}")
            session.delete(ev)
            
        # Delete incident image if it exists
        if inc.image_path:
            # Convert web path /static/incidents/... to absolute path
            local_path = os.path.join(config.BASE_DIR, inc.image_path.lstrip("/"))
            if os.path.exists(local_path):
                try:
                    os.remove(local_path)
                except Exception as e:
                    logger.warning(f"Failed to delete incident image {local_path}: {e}")
                    
        session.delete(inc)
        session.commit()
        return {"message": "Incident deleted successfully"}
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD STATS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/stats")
async def get_stats():
    session = get_session()
    try:
        total    = session.query(Incident).count()
        active   = session.query(Incident).filter_by(status="ACTIVE").count()
        high     = session.query(Incident).filter_by(threat_level="HIGH").count()
        medium   = session.query(Incident).filter_by(threat_level="MEDIUM").count()
        resolved = session.query(Incident).filter_by(status="RESOLVED").count()
        users    = session.query(User).count()

        # 7-day trend
        from sqlalchemy import func, cast, Date
        trend_rows = (
            session.query(
                func.date(Incident.timestamp).label("day"),
                func.count().label("count"),
            )
            .group_by(func.date(Incident.timestamp))
            .order_by(func.date(Incident.timestamp).desc())
            .limit(7)
            .all()
        )
        trends = [{"date": str(r.day), "count": r.count} for r in reversed(trend_rows)]

        return {
            "total_incidents": total,
            "active_incidents": active,
            "high_alerts": high,
            "medium_alerts": medium,
            "resolved": resolved,
            "total_users": users,
            "trends": trends,
            "audio_running": audio_detector.is_running,
        }
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  ALERT SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/settings")
async def get_settings():
    session = get_session()
    try:
        s = AlertSettings.get(session)
        return {
            "email_enabled":   s.email_enabled,
            "sms_enabled":     s.sms_enabled,
            "threshold":       s.threshold,
            "recipient_email": s.recipient_email,
            "recipient_phone": s.recipient_phone,
        }
    finally:
        session.close()


@app.put("/api/settings")
async def update_settings(request: Request):
    data = await request.json()
    session = get_session()
    try:
        s = AlertSettings.get(session)
        for field in ["email_enabled", "sms_enabled", "threshold", "recipient_email", "recipient_phone"]:
            if field in data:
                setattr(s, field, data[field])
        session.commit()
        return {"message": "Settings updated"}
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  VIDEO UPLOAD ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/api/upload/media")
async def upload_media(file: UploadFile = File(...)):
    """Upload an image or video file for offline analysis and save incidents."""
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: .{ext}")

    save_path = os.path.join(config.UPLOAD_DIR, f"{uuid.uuid4().hex}_{file.filename}")
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    incidents_found = []
    session = get_session()

    def _save_incident(frame, threat_data, result_data):
        ts = datetime.now()
        fname = f"upload_{ts.strftime('%Y%m%d_%H%M%S%f')}.jpg"
        img_path = os.path.join(config.INCIDENT_DIR, fname)
        cv2.imwrite(img_path, frame)

        incident = Incident(
            timestamp=ts,
            threat_level=threat_data["threat_level"],
            confidence=threat_data["threat_score"],
            threat_type=threat_data["threat_type"],
            location_lat=user_gps.get("lat") or 0.0,
            location_lng=user_gps.get("lng") or 0.0,
            location_name=user_gps.get("name") or "Offline Upload",
            video_confidence=threat_data["breakdown"].get("video", 0.0),
            audio_confidence=threat_data["breakdown"].get("audio", 0.0),
            action_confidence=threat_data["breakdown"].get("action", 0.0),
            detected_action=result_data.get("action", {}).get("action"),
            description="; ".join(threat_data.get("evidence", [])),
            image_path=f"/static/incidents/{fname}",
        )
        session.add(incident)
        session.commit()
        
        incidents_found.append({
            "id": incident.id,
            "threat_level": incident.threat_level,
            "threat_type": incident.threat_type,
            "description": incident.description,
            "image": incident.image_path
        })

        # Trigger emails/SMS for the uploaded threat
        timestamp_str = ts.strftime("%Y-%m-%d %H:%M:%S")
        location_dict = {
            "lat": incident.location_lat,
            "lng": incident.location_lng,
            "name": incident.location_name
        }
        try:
            alert_manager.trigger_alerts(
                incident_id=incident.id,
                threat_level=incident.threat_level,
                threat_type=incident.threat_type,
                timestamp=timestamp_str,
                description=f"Alert from uploaded media: {incident.description}",
                location=location_dict,
                image_path=img_path
            )
            incident.email_sent = alert_manager.email_enabled
            incident.sms_sent = alert_manager.sms_enabled
            session.commit()
        except Exception as e:
            logger.error(f"Failed to send alerts for upload media {incident.id}: {e}")

    try:
        # Prevent temporal bleed from live cam into offline video
        video_detector.reset_state()
        
        if ext in ["jpg", "jpeg", "png"]:
            # Process as an Image
            frame = cv2.imread(save_path)
            if frame is None:
                raise HTTPException(400, "Could not open image file")
            
            result = video_detector.process_frame(frame)
            threat = compute_threat_score(video_result=result)
            
            # Since an image is a single frame, we don't have temporal history,
            # but YOLO persons/weapons and basic MediaPipe pose/hands will fire.
            if threat["threat_level"] in ["MEDIUM", "HIGH"]:
                _save_incident(result.get("annotated_frame", frame), threat, result)
                
            return {
                "filename": file.filename,
                "type": "image",
                "incidents_found": len(incidents_found),
                "incidents": incidents_found,
            }

        else:
            # Process as a Video file
            cap = cv2.VideoCapture(save_path)
            if not cap.isOpened():
                raise HTTPException(400, "Could not open video file")

            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            frame_skip = max(1, int(fps / 5))
            frame_num = 0
            last_t = 0
            start_time = time.time()

            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                        
                    frame_num += 1
                    # To prevent taking forever, skip frames heavily
                    if frame_num % frame_skip != 0:
                        continue

                    result = video_detector.process_frame(frame)
                    threat = compute_threat_score(video_result=result)

                    if threat["threat_level"] in ["MEDIUM", "HIGH"]:
                        now = time.time()
                        # Only save an incident every 5 seconds (of real-world processing time)
                        if now - last_t >= 5:
                            last_t = now
                            _save_incident(result.get("annotated_frame", frame), threat, result)
            finally:
                cap.release()

            return {
                "filename": file.filename,
                "type": "video",
                "total_frames": frame_num,
                "incidents_found": len(incidents_found),
                "incidents": incidents_found,
            }
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  SOS / PANIC BUTTON
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/api/sos")
async def sos_trigger(request: Request):
    """Manual SOS / panic button trigger."""
    data = await request.json()
    session = get_session()
    try:
        ts = datetime.now()
        incident = Incident(
            timestamp=ts,
            threat_level="HIGH",
            confidence=1.0,
            threat_type="SOS_TRIGGER",
            location_lat=data.get("latitude") or user_gps.get("lat"),
            location_lng=data.get("longitude") or user_gps.get("lng"),
            location_name=data.get("location_name", ""),
            description="Manual SOS / Panic button activated",
            source_type="manual",
        )
        session.add(incident)
        session.commit()

        incident_data = {
            "timestamp":    ts.strftime("%Y-%m-%d %H:%M:%S"),
            "confidence":   1.0,
            "threat_level": "HIGH",
            "threat_type":  "SOS_TRIGGER",
            "description":  "Manual SOS / Panic button activated by user",
            "location":     {
                "lat": incident.location_lat, "lng": incident.location_lng,
                "city": incident.location_name, "region": "",
            },
        }

        alert_settings = AlertSettings.get(session)
        e, s = trigger_alerts(incident_data, settings=alert_settings)
        incident.email_sent = e
        incident.sms_sent   = s
        session.commit()

        return {"message": "SOS alert sent!", "incident_id": incident.id, "email_sent": e, "sms_sent": s}
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  SIMULATE (DEMO)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/api/simulate")
async def simulate_threat(request: Request):
    """Simulate a threat for demo/testing purposes."""
    data = await request.json()
    level = data.get("level", "HIGH")
    session = get_session()
    try:
        ts = datetime.now()
        
        # Prioritize accurate GPS, fallback to a zero lat/lng to trigger IP-geo if needed, 
        # or keep the fallback as 0.0 to prevent hardcoded Hyderabad.
        lat = user_gps.get("lat") or 0.0
        lng = user_gps.get("lng") or 0.0
        loc_name = user_gps.get("name") or "User Location"
        
        incident = Incident(
            timestamp=ts,
            threat_level=level,
            confidence=0.92 if level == "HIGH" else 0.65,
            threat_type="SIMULATED",
            description=f"Simulated {level} threat for testing",
            location_lat=lat,
            location_lng=lng,
            location_name=loc_name,
        )
        session.add(incident)
        session.commit()
        return {"message": f"Simulated {level} incident created", "incident": incident.to_dict()}
    finally:
        session.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

def _serve_page(filename: str):
    path = os.path.join(config.STATIC_DIR, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    raise HTTPException(404, f"Page not found: {filename}")


@app.get("/", response_class=HTMLResponse)
async def page_index():
    return _serve_page("index.html")


@app.get("/dashboard", response_class=HTMLResponse)
async def page_dashboard():
    return _serve_page("dashboard.html")


@app.get("/login", response_class=HTMLResponse)
async def page_login():
    return _serve_page("login.html")


@app.get("/register", response_class=HTMLResponse)
async def page_register():
    return _serve_page("register.html")


@app.get("/live", response_class=HTMLResponse)
async def page_live():
    return _serve_page("live.html")


@app.get("/incidents", response_class=HTMLResponse)
async def page_incidents():
    return _serve_page("incidents.html")


@app.get("/upload", response_class=HTMLResponse)
async def page_upload():
    return _serve_page("upload.html")


@app.get("/settings", response_class=HTMLResponse)
async def page_settings():
    return _serve_page("settings.html")


@app.get("/police", response_class=HTMLResponse)
async def page_police():
    return _serve_page("police.html")


# ═══════════════════════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        reload=config.DEBUG_MODE,
    )
