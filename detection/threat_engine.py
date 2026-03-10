"""
WomenSafetyAI — Threat Engine
================================
Multi-modal fusion that combines video, audio, gesture, and scene
analysis into a single 0.0–1.0 threat score with severity levels.
"""

import os
import sys
import logging
from datetime import datetime
from typing import Dict, Any, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from detection.gesture_detection import calculate_gesture_threat_score

logger = logging.getLogger(__name__)


def compute_threat_score(
    video_result: Optional[Dict] = None,
    audio_result: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Combine all modalities into a unified threat assessment.

    Returns dict with: threat_score, threat_level, evidence list, breakdown
    """
    video_score  = 0.0
    action_score = 0.0
    audio_score  = 0.0
    gesture_score = 0.0
    evidence: list = []
    breakdown: dict = {}

    # ── 1. Video / Object detection contribution ─────────────────────────
    if video_result:
        threat_objs = video_result.get("threat_objects", [])
        if threat_objs:
            best_obj = max(threat_objs, key=lambda o: o["confidence"])
            video_score = best_obj["confidence"]
            evidence.append(f"Threat object: {best_obj['class']} ({best_obj['confidence']:.0%})")

        # Scene risk factor
        scene = video_result.get("scene", {})
        risk_factor = scene.get("risk_factor", 1.0)
        if scene.get("scenario") == "suspicious_proximity":
            video_score = max(video_score, 0.35)
            evidence.append("Suspicious proximity detected")
        elif scene.get("scenario") == "lone_person":
            evidence.append("Lone person – heightened risk")

        # Motion contribution
        motion = video_result.get("motion", 0.0)
        if motion > 0.04:
            motion_boost = min(motion * 3, 0.25)
            video_score = max(video_score, motion_boost)

        video_score *= risk_factor
        breakdown["video_raw"] = round(video_score, 3)

        # ── 2. Action / gesture contribution ─────────────────────────────
        gesture_result = video_result.get("gesture", {})
        posture_result = video_result.get("posture", {})
        action_result  = video_result.get("action", {})
        threat_action  = video_result.get("threat_action", {})

        # Pose action classifier
        if action_result.get("is_threat"):
            action_score = action_result["confidence"]
            evidence.append(f"Threat action: {action_result['action']} ({action_result['confidence']:.0%})")

        # Multi-person threat actions
        if threat_action.get("is_threat"):
            action_score = max(action_score, threat_action["confidence"])
            evidence.append(f"Multi-person threat: {threat_action['action']}")

        breakdown["action_raw"] = round(action_score, 3)

        # Gesture composite score
        gesture_score = calculate_gesture_threat_score(
            gesture_result, posture_result, action_result,
        )
        if gesture_result.get("detected"):
            evidence.append(
                f"Emergency gesture: {gesture_result['gesture']} ({gesture_result.get('confidence', 0):.0%})"
            )
        if posture_result.get("posture") not in ("normal", "unknown"):
            evidence.append(f"Abnormal posture: {posture_result['posture']}")

        breakdown["gesture_raw"] = round(gesture_score, 3)

    # ── 3. Audio contribution ────────────────────────────────────────────
    if audio_result and audio_result.get("type") == "detection":
        audio_score = audio_result.get("score", 0.0)
        kw = audio_result.get("matched", audio_result.get("keyword", ""))
        cat = audio_result.get("category", "distress_keyword")
        evidence.append(f"Audio alert: '{kw}' (category={cat}, score={audio_score:.0%})")

    breakdown["audio_raw"] = round(audio_score, 3)

    # ── 4. Multi-modal fusion ────────────────────────────────────────────
    weighted = (
        config.WEIGHT_VIDEO  * video_score  +
        config.WEIGHT_ACTION * action_score +
        config.WEIGHT_AUDIO  * audio_score
    )

    # Gesture boost (additive)
    if gesture_score > 0:
        weighted += config.GESTURE_WEIGHT * gesture_score

    # High-severity overrides (audio or gesture)
    if audio_score >= 0.95:
        weighted = max(weighted, 0.85)
        
    if gesture_score >= 0.60:
        weighted = max(weighted, 0.75) # Automatically pushes over THRESHOLD_MEDIUM

    if video_result and video_result.get("gesture", {}).get("gesture") == "hand_sos":
        weighted = 1.0 # Force maximum alert for explicit Hand SOS signal

    # Cap at 1.0
    threat_score = min(round(weighted, 3), 1.0)

    # ── 5. Determine threat level ────────────────────────────────────────
    if threat_score >= config.THRESHOLD_HIGH:
        threat_level = "HIGH"
    elif threat_score >= config.THRESHOLD_MEDIUM:
        threat_level = "MEDIUM"
    elif threat_score >= config.THRESHOLD_LOW:
        threat_level = "LOW"
    else:
        threat_level = "SAFE"

    # ── 6. Build threat type string ──────────────────────────────────────
    threat_types = []
    if video_result:
        for obj in video_result.get("threat_objects", []):
            threat_types.append(obj["class"].upper())
        if video_result.get("gesture", {}).get("detected"):
            threat_types.append("GESTURE")
        if video_result.get("action", {}).get("is_threat"):
            threat_types.append("ACTION")
    if audio_score > 0:
        threat_types.append("AUDIO")

    return {
        "threat_score": threat_score,
        "threat_level": threat_level,
        "threat_type":  ", ".join(threat_types) if threat_types else "NONE",
        "evidence":     evidence,
        "breakdown": {
            "video":   round(config.WEIGHT_VIDEO  * video_score,  3),
            "action":  round(config.WEIGHT_ACTION * action_score, 3),
            "audio":   round(config.WEIGHT_AUDIO  * audio_score,  3),
            "gesture": round(config.GESTURE_WEIGHT * gesture_score, 3),
            "total":   threat_score,
        },
        "timestamp": datetime.now().isoformat(),
    }


def should_trigger_alert(threat: Dict, last_alert_time: Optional[datetime] = None) -> bool:
    """Return True if the threat score warrants a new alert, respecting cooldown."""
    if threat["threat_level"] == "SAFE":
        return False
    if last_alert_time:
        elapsed = (datetime.now() - last_alert_time).total_seconds()
        if elapsed < config.COOLDOWN_SECONDS:
            return False
    return True
