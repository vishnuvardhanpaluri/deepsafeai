"""
WomenSafetyAI — Gesture Detection Module
==========================================
Emergency gesture detection, body posture analysis, and multi-person
threat action detection from MediaPipe pose landmarks.
"""

from typing import Dict, List, Any
import numpy as np


# ─────────────────────────────────────────────────────────────────────
#  Emergency Gesture Detection (8 gestures)
# ─────────────────────────────────────────────────────────────────────

def detect_emergency_gestures(landmarks, hands_landmarks=None) -> Dict[str, Any]:
    """
    Detect emergency gestures from pose landmarks.
    Returns: {detected, gesture, confidence, details, all_gestures}
    """
    if landmarks is None:
        return {"detected": False, "gesture": None, "confidence": 0.0, "all_gestures": []}

    try:
        lm = landmarks.landmark

        # Swap left/right because webcam feeds are mirrored horizontally
        nose           = lm[0]
        left_shoulder  = lm[12] # Inversed
        right_shoulder = lm[11]
        left_elbow     = lm[14]
        right_elbow    = lm[13]
        left_wrist     = lm[16]
        right_wrist    = lm[15]
        left_hip       = lm[24]
        right_hip      = lm[23]

        shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2
        shoulder_mid_y = (left_shoulder.y + right_shoulder.y) / 2
        
        # Estimate chest Y relative to shoulders instead of hips for laptop framing
        chest_y = shoulder_mid_y + 0.15

        gestures_detected: list = []

        # 1. HANDS RAISED — both wrists above shoulders (SOS / surrender)
        # In MediaPipe, Y=0 is the top of the frame. "Above" means smaller Y.
        if (left_wrist.y < left_shoulder.y - 0.15 and right_wrist.y < right_shoulder.y - 0.15):
            height = min(left_shoulder.y - left_wrist.y,
                         right_shoulder.y - right_wrist.y)
            confidence = min(0.97, 0.70 + height * 2)
            gestures_detected.append({
                "type": "hands_raised", "confidence": confidence,
                "description": "Both hands raised above head – SOS / surrender",
            })

        # 2. HANDS CLASPED — both wrists very close together near the chest (pleading/distress)
        # Relaxed X/Y distance requirements to < 0.20 and chest proximity to < 0.25 to account for camera angles
        if abs(left_wrist.x - right_wrist.x) < 0.20 and abs(left_wrist.y - right_wrist.y) < 0.20 and \
           abs((left_wrist.y + right_wrist.y) / 2 - chest_y) < 0.30:
            gestures_detected.append({
                "type": "hands_clasped", "confidence": 0.84,
                "description": "Hands tightly clasped at chest – pleading or restricted",
            })

        # 3. SOS SIGNAL — exactly one arm fully raised
        left_arm_up  = left_wrist.y  < left_elbow.y  < left_shoulder.y
        right_arm_up = right_wrist.y < right_elbow.y < right_shoulder.y
        if (left_arm_up or right_arm_up) and not (left_arm_up and right_arm_up):
            gestures_detected.append({
                "type": "sos_signal", "confidence": 0.76,
                "description": "One arm raised in SOS signal pattern",
            })

        # 4. THROAT GRAB — AT LEAST ONE wrist near neck
        neck_y = shoulder_mid_y - 0.05
        lw_at_neck = abs(left_wrist.y - neck_y) < 0.10 and abs(left_wrist.x - nose.x) < 0.10
        rw_at_neck = abs(right_wrist.y - neck_y) < 0.10 and abs(right_wrist.x - nose.x) < 0.10
        
        if lw_at_neck or rw_at_neck:
            gestures_detected.append({
                "type": "throat_grab", "confidence": 0.89,
                "description": "Hand(s) at throat/neck – choking or self-protection",
            })

        # 5. COVERING FACE — both wrists near nose, proportionally scaled by shoulder width
        shoulder_width = abs(left_shoulder.x - right_shoulder.x)
        face_radius = max(0.05, shoulder_width * 0.8)  # Dynamic radius based on how far away they are
        
        lw_dist = ((left_wrist.x - nose.x) ** 2 + (left_wrist.y - nose.y) ** 2) ** 0.5
        rw_dist = ((right_wrist.x - nose.x) ** 2 + (right_wrist.y - nose.y) ** 2) ** 0.5
        
        # Wrists must be within the dynamic face radius AND physically higher than the shoulders
        if lw_dist < face_radius and rw_dist < face_radius and left_wrist.y < shoulder_mid_y and right_wrist.y < shoulder_mid_y:
            gestures_detected.append({
                "type": "covering_face", "confidence": 0.86,
                "description": "Both hands covering face – cowering or crying",
            })

        # 6. PUSHING AWAY — both wrists extended at shoulder height
        left_ext  = abs(left_wrist.x  - left_shoulder.x)
        right_ext = abs(right_wrist.x - right_shoulder.x)
        lw_at_sh  = abs(left_wrist.y  - left_shoulder.y)  < 0.18
        rw_at_sh  = abs(right_wrist.y - right_shoulder.y) < 0.18
        if left_ext > 0.15 and right_ext > 0.15 and lw_at_sh and rw_at_sh:
            gestures_detected.append({
                "type": "pushing_away", "confidence": 0.82,
                "description": "Both arms extended forward – pushing away",
            })

        # 7. CROSSED ARMS X — wrists crossed at chest
        wrists_at_chest = (abs(left_wrist.y - chest_y) < 0.25 and
                           abs(right_wrist.y - chest_y) < 0.25 and
                           left_wrist.y < shoulder_mid_y + 0.30 and 
                           right_wrist.y < shoulder_mid_y + 0.30)
        # Note: Since feed is mirrored, Left Wrist is physically on the right, meaning its X is GREATER than Right Wrist when crossed
        wrists_crossed  = (left_wrist.x > right_wrist.x)
        if wrists_at_chest and wrists_crossed:
            gestures_detected.append({
                "type": "crossed_arms_x", "confidence": 0.80,
                "description": "Arms crossed in X over chest – distress signal",
            })



        # 9. UNIVERSAL HAND SOS SIGNAL
        if hands_landmarks:
            for hand_lm in hands_landmarks:
                hlm = hand_lm.landmark
                # Logic: Thumb tip (4) is tucked toward pinky base (17) closer than the thumb joint (2)
                dist_4_17 = ((hlm[4].x - hlm[17].x)**2 + (hlm[4].y - hlm[17].y)**2)**0.5
                dist_2_17 = ((hlm[2].x - hlm[17].x)**2 + (hlm[2].y - hlm[17].y)**2)**0.5
                thumb_tucked = dist_4_17 < dist_2_17
                
                # Logic: All four fingers are folded down (tips have greater Y than the PIP middle joints)
                fingers_folded = (
                    hlm[8].y > hlm[6].y and
                    hlm[12].y > hlm[10].y and
                    hlm[16].y > hlm[14].y and
                    hlm[20].y > hlm[18].y
                )
                
                if thumb_tucked and fingers_folded:
                    gestures_detected.append({
                        "type": "hand_sos", "confidence": 0.95,
                        "description": "Universal Hand SOS Signal – Thumb tucked, fingers folded over",
                    })
                    break  # One hand doing the SOS is enough to trigger

        if gestures_detected:
            best = max(gestures_detected, key=lambda g: g["confidence"])
            return {
                "detected": True,
                "gesture": best["type"],
                "confidence": best["confidence"],
                "details": best["description"],
                "all_gestures": gestures_detected,
            }

        return {"detected": False, "gesture": None, "confidence": 0.0, "all_gestures": []}

    except Exception as e:
        return {"detected": False, "gesture": None, "confidence": 0.0, "all_gestures": []}


# ─────────────────────────────────────────────────────────────────────
#  Posture Analysis (temporal)
# ─────────────────────────────────────────────────────────────────────

def analyze_body_posture(landmarks, pose_history: List[Any]) -> Dict[str, Any]:
    """Analyze body posture and movement patterns over time."""
    if not landmarks:
        return {"posture": "unknown", "is_defensive": False, "confidence": 0.0}

    try:
        lm = landmarks.landmark
        nose           = lm[0]
        left_shoulder  = lm[11]
        right_shoulder = lm[12]
        left_hip       = lm[23]
        right_hip      = lm[24]

        posture_type = "normal"
        is_defensive = False
        confidence = 0.5
        details: list = []

        # 1. COLLAPSE DETECTION
        if len(pose_history) >= 5:
            prev = pose_history[-5]
            if prev and hasattr(prev, "landmark"):
                vertical_drop = nose.y - prev.landmark[0].y
                if vertical_drop > 0.12:
                    posture_type = "collapse"
                    confidence = min(0.95, 0.65 + vertical_drop * 2)
                    details.append("Sudden vertical drop – potential collapse")

        # 2. HUNCHED / DEFENSIVE POSTURE
        nose_shoulder_dist = abs(nose.y - left_shoulder.y)
        if nose_shoulder_dist < 0.10: # Shoulders unusually high/close to face
            is_defensive = True
            posture_type = "defensive_hunched"
            confidence = max(confidence, 0.78)
            details.append("Hunched posture detected")

        # 3. HEAD SHAKING (temporal oscillation)
        if len(pose_history) >= 10:
            nose_xs = []
            for p in pose_history[-10:]:
                if p and hasattr(p, "landmark"):
                    nose_xs.append(p.landmark[0].x)
            if len(nose_xs) >= 5:
                mean_x = sum(nose_xs) / len(nose_xs)
                variance = sum((x - mean_x) ** 2 for x in nose_xs) / len(nose_xs)
                if variance > 0.008:
                    posture_type = "head_shaking"
                    confidence = min(0.90, 0.55 + variance * 12)
                    details.append("Rapid head movement detected")

        # 4. ARM WAVING (temporal oscillation)
        if len(pose_history) >= 15:
            left_ys  = [p.landmark[15].y for p in pose_history[-15:] if p and hasattr(p, "landmark")]
            right_ys = [p.landmark[16].y for p in pose_history[-15:] if p and hasattr(p, "landmark")]

            def _direction_changes(seq):
                c = 0
                for i in range(1, len(seq) - 1):
                    if (seq[i] - seq[i - 1]) * (seq[i + 1] - seq[i]) < 0:
                        c += 1
                return c

            if (_direction_changes(left_ys) >= 3 if len(left_ys) >= 3 else False) or \
               (_direction_changes(right_ys) >= 3 if len(right_ys) >= 3 else False):
                posture_type = "arm_waving"
                confidence = 0.86
                details.append("Arm waving pattern detected")

        return {
            "posture": posture_type,
            "is_defensive": is_defensive,
            "confidence": confidence,
            "details": "; ".join(details) if details else "Normal posture",
        }

    except Exception:
        return {"posture": "unknown", "is_defensive": False, "confidence": 0.0}


# ─────────────────────────────────────────────────────────────────────
#  Threat Action Detection (multi-person)
# ─────────────────────────────────────────────────────────────────────

def detect_threat_actions(person_boxes: List, landmarks_buffer: List) -> Dict[str, Any]:
    """Detect threat actions based on multi-person tracking and movement."""
    if not person_boxes or len(person_boxes) < 1:
        return {"action": None, "confidence": 0.0, "is_threat": False}

    try:
        threat_actions: list = []

        # 1. CHASING (2+ people close together)
        if len(person_boxes) >= 2:
            for i, box1 in enumerate(person_boxes):
                for j, box2 in enumerate(person_boxes[i + 1:], i + 1):
                    cx1 = (box1[0] + box1[2]) / 2
                    cy1 = (box1[1] + box1[3]) / 2
                    cx2 = (box2[0] + box2[2]) / 2
                    cy2 = (box2[1] + box2[3]) / 2
                    dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
                    if dist < 150:
                        threat_actions.append({
                            "action": "chasing", "confidence": 0.72,
                            "description": "Two persons in close proximity – potential chasing",
                        })

        # 2. AGGRESSIVE APPROACH (large bounding box)
        if person_boxes:
            largest = max(person_boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            area = (largest[2] - largest[0]) * (largest[3] - largest[1])
            if area > 50000:
                threat_actions.append({
                    "action": "aggressive_approach", "confidence": 0.68,
                    "description": "Person very close to camera – potential aggression",
                })

        # 3. ESCAPE ATTEMPT (rapid movement)
        if len(landmarks_buffer) >= 8:
            positions = []
            for entry in landmarks_buffer[-8:]:
                if entry and hasattr(entry, "landmark"):
                    positions.append((entry.landmark[0].x, entry.landmark[0].y))
            if len(positions) >= 5:
                total = sum(
                    ((positions[i][0] - positions[i - 1][0]) ** 2 +
                     (positions[i][1] - positions[i - 1][1]) ** 2) ** 0.5
                    for i in range(1, len(positions))
                )
                if total > 0.4:
                    threat_actions.append({
                        "action": "escape_attempt",
                        "confidence": min(0.85, 0.55 + total),
                        "description": "Rapid movement – potential escape attempt",
                    })

        if threat_actions:
            best = max(threat_actions, key=lambda a: a["confidence"])
            return {
                "action": best["action"],
                "confidence": best["confidence"],
                "is_threat": best["confidence"] > 0.55,
                "details": best["description"],
                "all_actions": threat_actions,
            }

        return {"action": None, "confidence": 0.0, "is_threat": False}

    except Exception:
        return {"action": None, "confidence": 0.0, "is_threat": False}


# ─────────────────────────────────────────────────────────────────────
#  Gesture Threat Scoring
# ─────────────────────────────────────────────────────────────────────

def calculate_gesture_threat_score(gestures: Dict, postures: Dict, actions: Dict) -> float:
    """Combined 0.0–1.0 threat score from gesture + posture + action analysis."""
    score = 0.0

    HIGH_PRIORITY = [
        "hands_raised", "defensive_posture", "sos_signal",
        "throat_grab", "covering_face", "pushing_away",
    ]
    LOW_PRIORITY = ["crossed_arms_x", "reaching_out"]

    # Gesture contribution (40 %)
    if gestures.get("detected"):
        g_conf = gestures.get("confidence", 0)
        g_type = gestures.get("gesture")
        if g_type in HIGH_PRIORITY:
            score += g_conf * 0.40
        elif g_type in LOW_PRIORITY:
            score += g_conf * 0.30
        else:
            score += g_conf * 0.25

    # Posture contribution (30 %)
    if postures.get("posture") not in ("normal", "unknown"):
        p_conf = postures.get("confidence", 0)
        if postures.get("is_defensive") or postures.get("posture") in ("collapse", "head_shaking", "arm_waving"):
            score += p_conf * 0.30

    # Action contribution (30 %)
    if actions.get("is_threat"):
        score += actions.get("confidence", 0) * 0.30

    return min(score, 1.0)
