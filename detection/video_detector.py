"""
WomenSafetyAI — Video Detector
=================================
YOLOv8 object detection + MediaPipe pose estimation + scene analysis
+ frame-differencing motion analysis + action classification.
"""

import os
import logging
import numpy as np
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False
    cv2 = None

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except Exception:
    MP_AVAILABLE = False

import config
from detection.gesture_detection import (
    detect_emergency_gestures,
    analyze_body_posture,
    detect_threat_actions,
)

logger = logging.getLogger(__name__)


# ── Pose-based action classifier ─────────────────────────────────────────────

_ACTION_MAP = {
    "beating":     {"description": "Downward striking/beating detected", "severity": 0.95},
    "slapping":    {"description": "Lateral slapping motion detected", "severity": 0.90},
    "fighting":    {"description": "Physical fight in progress",    "severity": 0.88},
    "attacking":   {"description": "Attacking motion detected",     "severity": 0.90},
    "choking":     {"description": "Choking / restraint detected",  "severity": 0.92},
    "grabbing":    {"description": "Grabbing / pulling detected",   "severity": 0.85},
    "harassment":  {"description": "Physical harassment / shoving",  "severity": 0.80},
    "struggling":  {"description": "Person struggling",             "severity": 0.80},
    "running":     {"description": "Running detected",              "severity": 0.55},
    "falling":     {"description": "Falling / collapse detected",   "severity": 0.70},
}


def classify_action(landmarks, pose_history: list) -> dict:
    """Classify threat actions from a single person's pose landmarks + history."""
    result = {"action": "normal", "confidence": 0.0, "is_threat": False}
    if not landmarks or not hasattr(landmarks, "landmark"):
        return result

    try:
        lm = landmarks.landmark
        left_wrist  = lm[15]
        right_wrist = lm[16]
        left_hip    = lm[23]
        right_hip   = lm[24]
        nose        = lm[0]
        left_shoulder  = lm[11]
        right_shoulder = lm[12]

        # Advanced motion analysis
        overall_velocity = 0.0
        wrist_dx_max = 0.0
        wrist_dy_max = 0.0
        sustained_motion_frames = 0
        
        if len(pose_history) >= 2:
            recent = [p for p in pose_history[-8:] if p and hasattr(p, "landmark")]
            if len(recent) >= 2:
                deltas = []
                wrist_dxs = []
                wrist_dys = []
                
                for i in range(1, len(recent)):
                    curr = recent[i].landmark
                    prev = recent[i-1].landmark
                    
                    # Body center velocity (nose)
                    dx = curr[0].x - prev[0].x
                    dy = curr[0].y - prev[0].y
                    dist = (dx**2 + dy**2)**0.5
                    deltas.append(dist)
                    
                    if dist > 0.015:
                        sustained_motion_frames += 1

                    # Wrist specific kinematics
                    lw_dx = abs(curr[15].x - prev[15].x)
                    lw_dy = curr[15].y - prev[15].y # positive is downward
                    rw_dx = abs(curr[16].x - prev[16].x)
                    rw_dy = curr[16].y - prev[16].y # positive is downward
                    
                    wrist_dxs.append(max(lw_dx, rw_dx))
                    wrist_dys.append(max(lw_dy, rw_dy))
                
                overall_velocity = sum(deltas) / len(deltas) if deltas else 0.0
                wrist_dx_max = max(wrist_dxs) if wrist_dxs else 0.0
                wrist_dy_max = max(wrist_dys) if wrist_dys else 0.0

        # General kinematics
        arm_ext = max(
            abs(left_wrist.x  - left_shoulder.x),
            abs(right_wrist.x - right_shoulder.x),
        )
        shoulder_hip_dist = abs(left_shoulder.y - left_hip.y)
        neck_y = (left_shoulder.y + right_shoulder.y) / 2 - 0.05

        # 1. SLAPPING — High horizontal wrist velocity, but NOT primarily vertical (to prevent triggering on 'hands raised')
        if wrist_dx_max > 0.035 and arm_ext > 0.12 and wrist_dx_max > abs(wrist_dy_max):
            return {"action": "slapping", "confidence": 0.88, "is_threat": True}

        # 2. BEATING — High downward wrist velocity + minimum arm extension
        if wrist_dy_max > 0.035 and arm_ext > 0.12:
            return {"action": "beating", "confidence": 0.90, "is_threat": True}

        # 3. FIGHTING — Sustained high energy movement from whole body & arms
        if sustained_motion_frames >= 4 and overall_velocity > 0.04 and max(wrist_dx_max, abs(wrist_dy_max)) > 0.04:
            return {"action": "fighting", "confidence": 0.85, "is_threat": True}

        # 4. CHOKING — AT LEAST ONE wrist at neck height/near face
        if (abs(left_wrist.y - neck_y) < 0.10 and abs(left_wrist.x - nose.x) < 0.10) or \
           (abs(right_wrist.y - neck_y) < 0.10 and abs(right_wrist.x - nose.x) < 0.10):
            return {"action": "choking", "confidence": 0.85, "is_threat": True}

        # 5. ATTACKING — arm extended forward rapidly (if not already slapping)
        if arm_ext > 0.25 and overall_velocity > 0.035:
            return {"action": "attacking", "confidence": 0.82, "is_threat": True}
            
        # 6. HARASSMENT / SHOVING — moderate sustained erratic movement without full strike speed
        if sustained_motion_frames >= 3 and overall_velocity > 0.025 and arm_ext > 0.18:
            return {"action": "harassment", "confidence": 0.75, "is_threat": True}

        # 7. GRABBING — one wrist far forward with some velocity
        if arm_ext > 0.28 and overall_velocity > 0.02:
            return {"action": "grabbing", "confidence": 0.72, "is_threat": True}

        # 8. STRUGGLING — moderate movement + defensive posture (hunched)
        if overall_velocity > 0.025 and shoulder_hip_dist < 0.20:
            return {"action": "struggling", "confidence": 0.70, "is_threat": True}

        # 9. RUNNING — high velocity, steady
        if overall_velocity > 0.04:
            return {"action": "running", "confidence": 0.65, "is_threat": True}

        # 10. FALLING — nose drops rapidly
        if len(pose_history) >= 3:
            prev = pose_history[-3]
            if prev and hasattr(prev, "landmark"):
                vertical_drop = nose.y - prev.landmark[0].y
                if vertical_drop > 0.10:
                    return {"action": "falling", "confidence": 0.75, "is_threat": True}

        return result
    except Exception as e:
        logger.debug("Action classify error: %s", e)
        return result


# ── VideoDetector class ──────────────────────────────────────────────────────

class VideoDetector:
    """Unified video detection engine: YOLOv8 + MediaPipe + scene analysis."""

    def __init__(self):
        self.yolo_model = None
        self.mp_pose    = None
        self.pose_proc  = None
        self.mp_hands   = None
        self.hands_proc = None

        self.frame_count = 0
        self.pose_history: list = []
        self.gesture_history: list = []
        self.prev_gray = None
        self.motion_scores: list = []

        # Caching for frame skip
        self.last_person_boxes = []
        self.last_threat_objects = []
        self.last_yolo_detections = []

        self._initialised = False

    def initialise(self):
        if self._initialised:
            return

        # YOLOv8
        if YOLO_AVAILABLE:
            model_path = os.path.join(config.MODELS_DIR, config.YOLO_MODEL)
            if not os.path.exists(model_path):
                model_path = config.YOLO_MODEL
            try:
                self.yolo_model = YOLO(model_path)
                logger.info("YOLOv8 loaded: %s", model_path)
            except Exception as e:
                logger.error("YOLOv8 load failed: %s", e)

        # MediaPipe Pose
        if MP_AVAILABLE:
            self.mp_pose = mp.solutions.pose
            self.pose_proc = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            logger.info("MediaPipe Pose initialised.")
            
            self.mp_hands = mp.solutions.hands
            self.hands_proc = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            logger.info("MediaPipe Hands initialised.")

        self._initialised = True

    def reset_state(self):
        """Clear temporal history (useful before processing a new offline video)."""
        self.frame_count = 0
        self.pose_history = []
        self.gesture_history = []
        self.prev_gray = None
        self.motion_scores = []
        self.last_person_boxes = []
        self.last_threat_objects = []
        self.last_yolo_detections = []

    def process_frame(self, frame: np.ndarray) -> dict:
        """Run full detection pipeline on a single video frame."""
        if not self._initialised:
            self.initialise()

        self.frame_count += 1
        result = {
            "frame_id":   self.frame_count,
            "detections": [],
            "persons":    0,
            "threat_objects": [],
            "gesture":    {"detected": False},
            "posture":    {"posture": "normal", "is_defensive": False, "confidence": 0.0},
            "action":     {"action": "normal", "is_threat": False, "confidence": 0.0},
            "threat_action": {"action": None, "is_threat": False, "confidence": 0.0},
            "scene":      {},
            "motion":     0.0,
        }

        h, w = frame.shape[:2]
        annotated = frame.copy()

        # ── 1. YOLOv8 object detection (with frame skip) ─────────────────
        if self.yolo_model:
            # Only run YOLO inference on every N frames to save CPU
            if self.frame_count % config.FRAME_SKIP == 1 or self.frame_count <= 1:
                person_boxes = []
                threat_objects = []
                current_detections = []
                try:
                    # Run YOLO inference
                    yolo_results = self.yolo_model(frame, conf=config.YOLO_CONFIDENCE_THRESHOLD, verbose=False)
                    for r in yolo_results:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            cls_name = self.yolo_model.names[cls_id]
                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = map(int, box.xyxy[0])

                            det = {"class": cls_name, "confidence": round(conf, 2), "bbox": [x1, y1, x2, y2]}
                            current_detections.append(det)

                            if cls_name == "person":
                                person_boxes.append([x1, y1, x2, y2])
                            elif cls_name in config.THREAT_OBJECTS:
                                threat_objects.append(det)
                except Exception as e:
                    logger.error("YOLO inference error: %s", e)
                
                # Cache the results
                self.last_person_boxes = person_boxes
                self.last_threat_objects = threat_objects
                self.last_yolo_detections = current_detections

        # Use cached detections
        person_boxes = self.last_person_boxes
        threat_objects = self.last_threat_objects
        
        # Draw bounding boxes from cache so they don't flicker on skipped frames
        for det in self.last_yolo_detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_name = det["class"]
            conf = det["confidence"]
            color = (0, 255, 0) if cls_name == "person" else ((0, 0, 255) if cls_name in config.THREAT_OBJECTS else (255, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label_txt = f"{cls_name} {conf:.0%}"
            cv2.putText(annotated, label_txt, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            result["detections"].append(det)

        result["persons"]        = len(person_boxes)
        result["threat_objects"] = threat_objects

        # ── 2. MediaPipe Pose estimation (single call per frame) ─────────
        landmarks = None
        if self.pose_proc:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pose_result = self.pose_proc.process(rgb)
                if pose_result.pose_landmarks:
                    landmarks = pose_result.pose_landmarks
                    self.pose_history.append(landmarks)
                    if len(self.pose_history) > config.POSE_BUFFER_SIZE:
                        self.pose_history.pop(0)

                    # Draw skeleton
                    mp.solutions.drawing_utils.draw_landmarks(
                        annotated, landmarks, self.mp_pose.POSE_CONNECTIONS,
                        mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=2),
                        mp.solutions.drawing_utils.DrawingSpec(color=(255, 0, 255), thickness=2),
                    )
                    
                    # LOGGING RAW CALIBRATION FOR DEBUGGING
                    lm = landmarks.landmark
                    lw_y, ls_y = lm[15].y, lm[11].y
                    rw_y, rs_y = lm[16].y, lm[12].y
                    logger.info(f"[CALIBRATION] L_Wrist:{lw_y:.2f} L_Shoulder:{ls_y:.2f} || R_Wrist:{rw_y:.2f} R_Shoulder:{rs_y:.2f}")

            except Exception as e:
                logger.debug("Pose estimation error: %s", e)

        # ── 2b. MediaPipe Hands estimation (conditional) ─────────
        hands_landmarks = None
        # Only search for hands if a person's body was detected
        if self.hands_proc and landmarks:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hands_result = self.hands_proc.process(rgb)
                if hands_result.multi_hand_landmarks:
                    hands_landmarks = hands_result.multi_hand_landmarks
                    for hand_lms in hands_landmarks:
                        mp.solutions.drawing_utils.draw_landmarks(
                            annotated, hand_lms, self.mp_hands.HAND_CONNECTIONS,
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                            mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2),
                        )
            except Exception as e:
                logger.debug("Hands estimation error: %s", e)

        # ── 3. Gesture + posture + action detection ──────────────────────
        if landmarks or hands_landmarks:
            raw_gesture = detect_emergency_gestures(landmarks, hands_landmarks)
            
            # Temporal Smoothing (3-out-of-5 voting)
            if raw_gesture["detected"]:
                self.gesture_history.append(raw_gesture["gesture"])
            else:
                self.gesture_history.append("normal")
                
            if len(self.gesture_history) > 5:
                self.gesture_history.pop(0)
                
            if raw_gesture["detected"]:
                current_type = raw_gesture["gesture"]
                if self.gesture_history.count(current_type) >= 3:
                    result["gesture"] = raw_gesture
                else:
                    # Filtered out (likely a false positive twitch)
                    result["gesture"] = {"detected": False, "gesture": None, "confidence": 0.0, "all_gestures": []}
            else:
                result["gesture"] = raw_gesture

        if landmarks:
            result["posture"] = analyze_body_posture(landmarks, self.pose_history)
            result["action"]  = classify_action(landmarks, self.pose_history)

        # ── 4. Multi-person threat actions ───────────────────────────────
        if person_boxes:
            result["threat_action"] = detect_threat_actions(person_boxes, self.pose_history)

        # ── 5. Motion analysis (frame differencing) ──────────────────────
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            if self.prev_gray is not None:
                diff = cv2.absdiff(self.prev_gray, gray)
                motion_level = float(np.mean(diff) / 255.0)
                self.motion_scores.append(motion_level)
                if len(self.motion_scores) > 30:
                    self.motion_scores.pop(0)
                result["motion"] = round(motion_level, 4)
            self.prev_gray = gray
        except Exception as e:
            logger.debug("Motion analysis error: %s", e)

        # ── 6. Scene analysis ────────────────────────────────────────────
        scene = {"person_count": len(person_boxes)}

        if len(person_boxes) == 1:
            scene["scenario"] = "lone_person"
            scene["risk_factor"] = config.LONE_PERSON_THREAT_MULTIPLIER
        elif len(person_boxes) == 2:
            b1, b2 = person_boxes[0], person_boxes[1]
            cx1, cy1 = (b1[0]+b1[2])/2, (b1[1]+b1[3])/2
            cx2, cy2 = (b2[0]+b2[2])/2, (b2[1]+b2[3])/2
            dist = ((cx1-cx2)**2 + (cy1-cy2)**2)**0.5 / max(w, 1)
            scene["proximity_normalized"] = round(dist, 3)
            if dist < config.FOLLOWING_DISTANCE_THRESHOLD:
                scene["scenario"] = "suspicious_proximity"
                scene["risk_factor"] = 1.3
            else:
                scene["scenario"] = "two_persons"
                scene["risk_factor"] = 1.0
        elif len(person_boxes) >= config.MULTIPLE_PERSONS_THRESHOLD:
            scene["scenario"] = "crowded"
            scene["risk_factor"] = 0.8
        else:
            scene["scenario"] = "empty"
            scene["risk_factor"] = 0.5

        result["scene"] = scene

        # ── Annotate gesture / threat on frame ───────────────────────────
        if result["gesture"].get("detected"):
            g = result["gesture"]
            cv2.putText(annotated, f"GESTURE: {g['gesture']} ({g['confidence']:.0%})",
                        (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if result["action"].get("is_threat"):
            a = result["action"]
            cv2.putText(annotated, f"ACTION: {a['action']} ({a['confidence']:.0%})",
                        (10, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        result["annotated_frame"] = annotated
        return result

    def release(self):
        if self.pose_proc:
            self.pose_proc.close()
