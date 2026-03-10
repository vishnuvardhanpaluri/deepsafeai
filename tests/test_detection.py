"""
WomenSafetyAI — Unit Tests
=============================
Tests for audio keyword matching, gesture detection, threat scoring,
and config validation.
"""

import sys
import os
import unittest
from unittest.mock import MagicMock
from datetime import datetime

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detection.audio_keywords import match_distress_keywords, soundex
import config


# ============================================================
#  Fuzzy / Phonetic Keyword Matching
# ============================================================

class TestFuzzyKeywordMatching(unittest.TestCase):
    """Test fuzzy + phonetic keyword matching module."""

    KEYWORDS = config.DISTRESS_KEYWORDS

    def test_exact_match(self):
        result = match_distress_keywords("please help me now", self.KEYWORDS)
        self.assertTrue(result["detected"])
        self.assertIn(result["keyword"], ["help", "help me"])
        self.assertEqual(result["method"], "exact")
        self.assertGreaterEqual(result["confidence"], 0.90)

    def test_exact_single_word(self):
        result = match_distress_keywords("stop right there", self.KEYWORDS)
        self.assertTrue(result["detected"])
        self.assertEqual(result["keyword"], "stop")
        self.assertEqual(result["method"], "exact")

    def test_fuzzy_match(self):
        result = match_distress_keywords("halp me", self.KEYWORDS, fuzzy_threshold=0.70)
        self.assertTrue(result["detected"])
        self.assertGreater(result["confidence"], 0.0)

    def test_phonetic_match(self):
        result = match_distress_keywords("madad", self.KEYWORDS)
        self.assertTrue(result["detected"])

    def test_no_false_positive(self):
        result = match_distress_keywords("the weather is nice today", self.KEYWORDS)
        self.assertFalse(result["detected"])

    def test_multilingual_hindi(self):
        result = match_distress_keywords("bachao bachao", self.KEYWORDS)
        self.assertTrue(result["detected"])
        self.assertEqual(result["keyword"], "bachao")

    def test_multilingual_telugu(self):
        result = match_distress_keywords("kapadandi please", self.KEYWORDS)
        self.assertTrue(result["detected"])
        self.assertEqual(result["keyword"], "kapadandi")

    def test_multilingual_tamil(self):
        result = match_distress_keywords("udavi udavi", self.KEYWORDS)
        self.assertTrue(result["detected"])
        self.assertEqual(result["keyword"], "udavi")

    def test_empty_input(self):
        result = match_distress_keywords("", self.KEYWORDS)
        self.assertFalse(result["detected"])

    def test_phrase_match(self):
        result = match_distress_keywords("please let me go right now", self.KEYWORDS)
        self.assertTrue(result["detected"])
        self.assertEqual(result["keyword"], "let me go")

    def test_soundex_basic(self):
        self.assertEqual(soundex("Robert"), soundex("Rupert"))
        self.assertNotEqual(soundex("Robert"), soundex("Smith"))


# ============================================================
#  Gesture Detection
# ============================================================

class MockLandmark:
    def __init__(self, x=0.5, y=0.5, z=0.0, visibility=0.9):
        self.x, self.y, self.z, self.visibility = x, y, z, visibility


class MockLandmarks:
    def __init__(self, overrides=None):
        defaults = {
            0:  MockLandmark(0.50, 0.25),    # nose
            11: MockLandmark(0.42, 0.40),    # left_shoulder
            12: MockLandmark(0.58, 0.40),    # right_shoulder
            13: MockLandmark(0.38, 0.50),    # left_elbow
            14: MockLandmark(0.62, 0.50),    # right_elbow
            15: MockLandmark(0.35, 0.60),    # left_wrist
            16: MockLandmark(0.65, 0.60),    # right_wrist
            23: MockLandmark(0.44, 0.65),    # left_hip
            24: MockLandmark(0.56, 0.65),    # right_hip
        }
        if overrides:
            defaults.update(overrides)
        self.landmark = [MockLandmark()] * 33
        for idx, lm in defaults.items():
            self.landmark[idx] = lm


class TestGestureDetection(unittest.TestCase):

    def setUp(self):
        from detection.gesture_detection import detect_emergency_gestures, calculate_gesture_threat_score
        self.detect = detect_emergency_gestures
        self.score_fn = calculate_gesture_threat_score

    def test_hand_sos(self):
        class MockHandLandmark:
            def __init__(self, x=0.5, y=0.5):
                self.x, self.y = x, y
                
        class MockHand:
            def __init__(self):
                # Simulate thumb tucked and fingers folded
                self.landmark = [MockHandLandmark()] * 21
                self.landmark[2] = MockHandLandmark(0.40, 0.60)  # thumb joint
                self.landmark[4] = MockHandLandmark(0.50, 0.50)  # thumb tip
                self.landmark[17] = MockHandLandmark(0.60, 0.50) # pinky base
                
                # folded fingers
                self.landmark[6] = MockHandLandmark(0.50, 0.40)
                self.landmark[8] = MockHandLandmark(0.50, 0.45)
                self.landmark[10] = MockHandLandmark(0.53, 0.40)
                self.landmark[12] = MockHandLandmark(0.53, 0.45)
                self.landmark[14] = MockHandLandmark(0.56, 0.40)
                self.landmark[16] = MockHandLandmark(0.56, 0.45)
                self.landmark[18] = MockHandLandmark(0.59, 0.40)
                self.landmark[20] = MockHandLandmark(0.59, 0.45)

        lm = MockLandmarks()  # Body in relaxed pose
        hand = MockHand()
        
        # Test detection
        result = self.detect(lm, hands_landmarks=[hand])
        self.assertTrue(result["detected"])
        self.assertEqual(result["gesture"], "hand_sos")

    def test_hands_raised(self):
        lm = MockLandmarks({
            15: MockLandmark(0.35, 0.10),
            16: MockLandmark(0.65, 0.10),
        })
        result = self.detect(lm)
        self.assertTrue(result["detected"])
        self.assertEqual(result["gesture"], "hands_raised")

    def test_defensive_posture(self):
        lm = MockLandmarks({
            15: MockLandmark(0.48, 0.30),
            16: MockLandmark(0.52, 0.30),
        })
        result = self.detect(lm)
        self.assertTrue(result["detected"])
        self.assertIn(result["gesture"], ["defensive_posture", "covering_face", "throat_grab"])

    def test_throat_grab(self):
        neck_y = 0.35
        lm = MockLandmarks({
            15: MockLandmark(0.47, neck_y, visibility=0.9),
            16: MockLandmark(0.53, neck_y, visibility=0.9),
        })
        result = self.detect(lm)
        self.assertTrue(result["detected"])
        self.assertIn(result["gesture"], ["throat_grab", "defensive_posture", "covering_face"])

    def test_covering_face(self):
        lm = MockLandmarks({
            15: MockLandmark(0.48, 0.24, visibility=0.9),
            16: MockLandmark(0.52, 0.26, visibility=0.9),
        })
        result = self.detect(lm)
        self.assertTrue(result["detected"])

    def test_crossed_arms_x(self):
        chest_y = (0.40 + 0.65) / 2
        lm = MockLandmarks({
            15: MockLandmark(0.62, chest_y, visibility=0.9),
            16: MockLandmark(0.38, chest_y, visibility=0.9),
        })
        result = self.detect(lm)
        self.assertTrue(result["detected"])
        self.assertIn(result["gesture"], ["crossed_arms_x", "defensive_posture", "pushing_away"])

    def test_normal_pose_no_detection(self):
        # A truly relaxed pose with wrists down by the hips
        lm = MockLandmarks({
            15: MockLandmark(0.35, 0.80, visibility=0.9),
            16: MockLandmark(0.65, 0.80, visibility=0.9),
        })
        result = self.detect(lm)
        if result["detected"]:
            print(f"\\nFALSE POSITIVE DETECTED: {result['gesture']}")
            print(f"All gestures: {result.get('all_gestures', [])}")
        self.assertFalse(result["detected"])

    def test_score_high_priority(self):
        gesture = {"detected": True, "gesture": "throat_grab", "confidence": 0.88}
        posture = {"posture": "normal", "is_defensive": False, "confidence": 0.0}
        action  = {"is_threat": False, "confidence": 0.0}
        score = self.score_fn(gesture, posture, action)
        self.assertGreater(score, 0.3)

    def test_score_no_detections(self):
        gesture = {"detected": False}
        posture = {"posture": "normal", "is_defensive": False}
        action  = {"is_threat": False, "confidence": 0.0}
        score = self.score_fn(gesture, posture, action)
        self.assertEqual(score, 0.0)


# ============================================================
#  Threat Engine
# ============================================================

class TestThreatEngine(unittest.TestCase):

    def test_safe_when_no_signals(self):
        from detection.threat_engine import compute_threat_score
        result = compute_threat_score(video_result=None, audio_result=None)
        self.assertEqual(result["threat_level"], "SAFE")
        self.assertEqual(result["threat_score"], 0.0)

    def test_audio_only(self):
        from detection.threat_engine import compute_threat_score
        audio = {"type": "detection", "score": 0.95, "matched": "help me", "category": "distress_keyword"}
        result = compute_threat_score(audio_result=audio)
        self.assertGreater(result["threat_score"], 0.0)
        self.assertIn("AUDIO", result["threat_type"])

    def test_should_trigger_cooldown(self):
        from detection.threat_engine import should_trigger_alert
        threat = {"threat_level": "HIGH", "threat_score": 0.9}
        self.assertTrue(should_trigger_alert(threat, None))
        self.assertFalse(should_trigger_alert(threat, datetime.utcnow()))


# ============================================================
#  Config Validation
# ============================================================

class TestConfigValidation(unittest.TestCase):

    def test_keyword_db_structure(self):
        for lang, categories in config.HARASSMENT_KEYWORDS.items():
            self.assertIsInstance(categories, dict, f"Language '{lang}' should be dict")
            for cat_name, words in categories.items():
                self.assertIsInstance(words, list, f"{lang}.{cat_name} should be a list")
                self.assertGreater(len(words), 0, f"{lang}.{cat_name} should not be empty")

    def test_threshold_ranges(self):
        self.assertGreater(config.THRESHOLD_HIGH, config.THRESHOLD_MEDIUM)
        self.assertGreater(config.THRESHOLD_MEDIUM, config.THRESHOLD_LOW)
        self.assertGreater(config.THRESHOLD_LOW, 0)

    def test_weights_sum(self):
        total = config.WEIGHT_VIDEO + config.WEIGHT_ACTION + config.WEIGHT_AUDIO
        self.assertAlmostEqual(total, 1.0, places=2)


# ============================================================
#  Auth
# ============================================================

class TestAuth(unittest.TestCase):

    def test_hash_and_verify(self):
        from auth.auth_manager import hash_password, verify_password
        hashed = hash_password("test_password_123")
        self.assertTrue(verify_password("test_password_123", hashed))
        self.assertFalse(verify_password("wrong_password", hashed))

    def test_jwt_roundtrip(self):
        from auth.auth_manager import create_token, decode_token
        token = create_token("user-1", "test@example.com", "user", "Test User")
        payload = decode_token(token)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["sub"], "user-1")
        self.assertEqual(payload["email"], "test@example.com")
        self.assertEqual(payload["role"], "user")

    def test_jwt_invalid(self):
        from auth.auth_manager import decode_token
        self.assertIsNone(decode_token("invalid.token.here"))
        self.assertIsNone(decode_token(""))


if __name__ == "__main__":
    unittest.main()
