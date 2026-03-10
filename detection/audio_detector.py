"""
WomenSafetyAI — Vosk Offline Audio Detector
=============================================
Thread-based microphone capture → Vosk speech-to-text → keyword matching.
Supports English, Hindi, and Telugu models.
Emits transcript and detection events via a thread-safe queue.
"""

import os
import sys
import json
import threading
import queue
import time
import logging
import math
import numpy as np
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Optional imports — graceful degradation
try:
    import sounddevice as sd
    SD_AVAILABLE = True
except ImportError:
    SD_AVAILABLE = False

try:
    from vosk import Model as VoskModel, KaldiRecognizer, SetLogLevel
    SetLogLevel(-1)
    VOSK_AVAILABLE = True
except ImportError:
    VOSK_AVAILABLE = False

try:
    from langdetect import detect as lang_detect, DetectorFactory
    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

import config
from detection.audio_keywords import match_distress_keywords

logger = logging.getLogger(__name__)

_FORMAT   = 'int16' if SD_AVAILABLE else None
_CHANNELS = 1
_RATE     = 16000
_CHUNK    = 4096


def _load_vosk_model(path: str, label: str):
    if not path or not os.path.isdir(path):
        logger.warning("Vosk %s model not found at '%s'.", label, path)
        return None
    try:
        m = VoskModel(path)
        logger.info("Vosk %s model loaded from '%s'.", label, path)
        return m
    except Exception as exc:
        logger.error("Failed to load Vosk %s model: %s", label, exc)
        return None


class AudioDetector:
    """
    Thread-based offline audio harassment detector.
    Emits event types: 'transcript', 'detection', 'error'.
    """

    def __init__(self, chunk_duration: int = None):
        self.chunk_duration = chunk_duration or config.AUDIO_CHUNK_SECONDS
        self.sample_rate    = config.AUDIO_SAMPLE_RATE

        self._stop_event   = threading.Event()
        self._event_queue  = queue.Queue(maxsize=200)
        self._thread       = None
        self._running      = False

        self._model_en  = None
        self._model_hi  = None
        self._model_te  = None
        self._models_loaded = False

        if not VOSK_AVAILABLE:
            logger.warning("Vosk not installed — run: pip install vosk")
        if not SD_AVAILABLE:
            logger.warning("SoundDevice not installed — run: pip install sounddevice")

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self):
        if self._running:
            return
        if not VOSK_AVAILABLE:
            raise RuntimeError("Vosk not installed. Run: pip install vosk")
        if not SD_AVAILABLE:
            raise RuntimeError("SoundDevice not installed. Run: pip install sounddevice")

        self._load_models()

        if not any([self._model_en, self._model_hi, self._model_te]):
            raise RuntimeError(
                "No Vosk models found. Download models into the models/ folder."
            )

        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("AudioDetector started (offline Vosk).")

    def stop(self):
        self._stop_event.set()
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("AudioDetector stopped.")

    @property
    def is_running(self) -> bool:
        return self._running

    def get_event_nowait(self) -> Optional[dict]:
        try:
            return self._event_queue.get_nowait()
        except queue.Empty:
            return None

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load_models(self):
        if self._models_loaded:
            return
        self._model_en = _load_vosk_model(config.VOSK_MODEL_EN, "English")
        self._model_hi = _load_vosk_model(config.VOSK_MODEL_HI, "Hindi")
        self._model_te = _load_vosk_model(config.VOSK_MODEL_TE, "Telugu")
        self._models_loaded = True

    def _capture_loop(self):
        """Main mic capture + Vosk recognition loop."""
        stream = None
        try:
            stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=_CHUNK,
                dtype=_FORMAT,
                channels=_CHANNELS
            )
            stream.start()
        except Exception as exc:
            logger.error("Could not open microphone: %s", exc)
            self._running = False
            self._event_queue.put_nowait({
                "type": "error",
                "message": f"Microphone error: {exc}",
                "timestamp": datetime.now().isoformat(),
            })
            return

        # Build one recogniser per available model
        recognisers = []
        if self._model_en:
            recognisers.append(("english", KaldiRecognizer(self._model_en, self.sample_rate)))
        if self._model_hi:
            recognisers.append(("hindi", KaldiRecognizer(self._model_hi, self.sample_rate)))
        if self._model_te:
            recognisers.append(("telugu", KaldiRecognizer(self._model_te, self.sample_rate)))

        logger.info("Mic open — listening with %d Vosk model(s)…", len(recognisers))

        while not self._stop_event.is_set():
            try:
                data, overflow = stream.read(_CHUNK)
                raw_bytes = bytes(data)
                
                # --- High Pitch / Scream Detection ---
                audio_np = np.frombuffer(raw_bytes, dtype=np.int16)
                if len(audio_np) > 0:
                    # 1. Volume (RMS in decibels)
                    rms = np.sqrt(np.mean(np.square(audio_np.astype(np.float32))))
                    db = 20 * math.log10(rms + 1e-10)
                    
                    # 2. Pitch (Zero Crossing Rate estimation to rough Hz)
                    crossings = np.nonzero(np.diff(audio_np > 0))[0]
                    zcr = len(crossings) / (len(audio_np) / self.sample_rate)
                    pitch_hz = zcr / 2.0  # approximate dominant frequency
                    
                    if db > config.AUDIO_DB_THRESHOLD and pitch_hz > config.AUDIO_PITCH_THRESHOLD:
                        if not self._event_queue.full():
                            # High pitch scream detected -> immediate alert bypass
                            ts = datetime.now().isoformat()
                            self._event_queue.put_nowait({
                                "type": "detection",
                                "timestamp": ts,
                                "transcript": "[HIGH PITCH SCREAM]",
                                "language": "english",
                                "category": "distress_sound",
                                "matched": "scream",
                                "all_matches": [],
                                "score": 1.0,
                                "severity": "HIGH",
                                "source": "Audio",
                                "method": "acoustic_analysis",
                            })
                            # Sleep briefly to avoid flooding the queue on continuous screaming
                            time.sleep(1.0)
                            continue # Skip STT on this loud frame
                
                for lang_hint, rec in recognisers:
                    if rec.AcceptWaveform(raw_bytes):
                        result = json.loads(rec.Result())
                        text = result.get("text", "").strip()
                        if text:
                            self._process_transcript(text, lang_hint)
            except Exception as exc:
                logger.exception("Audio capture error: %s", exc)
                time.sleep(0.5)

        # Flush any final partial results
        for lang_hint, rec in recognisers:
            try:
                result = json.loads(rec.FinalResult())
                text = result.get("text", "").strip()
                if text:
                    self._process_transcript(text, lang_hint)
            except Exception:
                pass

        if stream:
            stream.stop()
            stream.close()

    def _process_transcript(self, transcript: str, lang_hint: str):
        """Emit a transcript event, and a detection event if keywords match."""
        ts = datetime.now().isoformat()
        lang_key = self._detect_language(transcript) or lang_hint

        # Always emit raw transcript
        transcript_event = {
            "type": "transcript",
            "timestamp": ts,
            "transcript": transcript,
            "language": lang_key,
        }
        if not self._event_queue.full():
            self._event_queue.put_nowait(transcript_event)

        # ── Strategy 0: Unconditional High-Severity Override ─────────────
        transcript_lower = transcript.lower()
        high_sev = [k.lower() for k in config.HIGH_SEVERITY_KEYWORDS]
        for hw in high_sev:
            if hw in transcript_lower:
                detection = {
                    "timestamp": ts,
                    "transcript": transcript,
                    "language": lang_key,
                    "category": "high_severity_override",
                    "matched": hw,
                    "all_matches": [{"word": hw, "category": "critical_emergency", "score": 1.0}],
                    "score": 1.0,
                    "severity": "HIGH",
                    "source": "Audio",
                    "method": "exact_override",
                }
                if not self._event_queue.full():
                    self._event_queue.put_nowait({**detection, "type": "detection"})
                return

        # ── Strategy 1: multi-language harassment keyword scan ────────────
        detection = self._match_harassment_keywords(transcript, lang_key)

        # ── Strategy 2: fuzzy/phonetic distress keyword scan ─────────────
        if not detection:
            kw_result = match_distress_keywords(
                transcript,
                config.DISTRESS_KEYWORDS,
                fuzzy_threshold=config.KEYWORD_FUZZY_THRESHOLD,
            )
            if kw_result["detected"]:
                detection = {
                    "timestamp": ts,
                    "transcript": transcript,
                    "language": lang_key,
                    "category": "distress_keyword",
                    "matched": kw_result["keyword"],
                    "all_matches": kw_result["all_matches"],
                    "score": round(kw_result["confidence"], 2),
                    "severity": "HIGH" if kw_result["confidence"] >= 0.90 else "MEDIUM",
                    "source": "Audio",
                    "method": kw_result["method"],
                }

        if detection:
            detection["type"] = "detection"
            if not self._event_queue.full():
                self._event_queue.put_nowait(detection)

    def _detect_language(self, text: str) -> str:
        if not LANGDETECT_AVAILABLE or not text.strip():
            return "english"
        try:
            iso = lang_detect(text)
            return config.LANG_MAP.get(iso, "english")
        except Exception:
            return "english"

    def _match_harassment_keywords(self, transcript: str, lang_key: str) -> Optional[dict]:
        """Scan the multi-language harassment keyword database."""
        text_lower = transcript.lower()
        keyword_db = config.HARASSMENT_KEYWORDS

        best_score = 0.0
        best_category = ""
        best_word = ""
        all_matches = []

        search_order = [lang_key] + [k for k in keyword_db if k != lang_key]

        for language in search_order:
            for category, words in keyword_db.get(language, {}).items():
                for word in words:
                    if word.lower() in text_lower:
                        score = config.CATEGORY_SCORE.get(category, 0.40)
                        all_matches.append({
                            "word": word, "category": category,
                            "language": language, "score": score,
                        })
                        if score > best_score:
                            best_score = score
                            best_category = category
                            best_word = word
                            lang_key = language

        if not all_matches:
            return None

        severity = "HIGH" if best_score >= 0.90 else "MEDIUM" if best_score >= 0.65 else "LOW"

        return {
            "timestamp":  datetime.now().isoformat(),
            "transcript": transcript,
            "language":   lang_key,
            "category":   best_category,
            "matched":    best_word,
            "all_matches": all_matches,
            "score":      round(best_score, 2),
            "severity":   severity,
            "source":     "Audio",
        }
