"""
DeepSafe — Unified Configuration
================================
All secrets loaded from `.env`; everything else has sensible defaults.
"""

import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# ── Server ────────────────────────────────────────────────────────────────────
SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("SERVER_PORT", 8000))
DEBUG_MODE  = os.getenv("DEBUG_MODE", "false").lower() == "true"
SECRET_KEY  = os.getenv("SECRET_KEY", "womensafety_secret_change_in_production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_HOURS = 24

# ── Database ──────────────────────────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{os.path.join(BASE_DIR, 'womensafety.db')}")

# ── File Storage ──────────────────────────────────────────────────────────────
DATA_DIR     = os.path.join(BASE_DIR, "data")
UPLOAD_DIR   = os.path.join(DATA_DIR, "uploads")
EVIDENCE_DIR = os.path.join(DATA_DIR, "evidence")
MODELS_DIR   = os.path.join(BASE_DIR, "models")
STATIC_DIR   = os.path.join(BASE_DIR, "static")
INCIDENT_DIR = os.path.join(STATIC_DIR, "incidents")

for _d in [DATA_DIR, UPLOAD_DIR, EVIDENCE_DIR, MODELS_DIR, STATIC_DIR, INCIDENT_DIR]:
    os.makedirs(_d, exist_ok=True)

# ── Email (Gmail SMTP) ───────────────────────────────────────────────────────
GMAIL_USER      = os.getenv("GMAIL_USER", "")
GMAIL_PASSWORD  = os.getenv("GMAIL_PASSWORD", "")
RECIPIENT_EMAIL = os.getenv("RECIPIENT_EMAIL", "")

# ── Twilio (SMS) ──────────────────────────────────────────────────────────────
TWILIO_ACCOUNT_SID  = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN   = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER", "")
RECIPIENT_PHONE     = os.getenv("RECIPIENT_PHONE", "")

# ── YOLOv8 ────────────────────────────────────────────────────────────────────
YOLO_MODEL               = os.getenv("YOLO_MODEL", "yolov8n.pt")
YOLO_CONFIDENCE_THRESHOLD = float(os.getenv("YOLO_CONFIDENCE", 0.45))

# ── Detection thresholds ─────────────────────────────────────────────────────
HARASSMENT_THRESHOLD = float(os.getenv("HARASSMENT_THRESHOLD", 0.38))
PROXIMITY_THRESHOLD  = float(os.getenv("PROXIMITY_THRESHOLD", 0.40))
COOLDOWN_SECONDS     = int(os.getenv("COOLDOWN_SECONDS", 20))

# ── Multi-modal Fusion Weights ───────────────────────────────────────────────
WEIGHT_VIDEO   = float(os.getenv("WEIGHT_VIDEO",  0.40))
WEIGHT_ACTION  = float(os.getenv("WEIGHT_ACTION", 0.35))
WEIGHT_AUDIO   = float(os.getenv("WEIGHT_AUDIO",  0.25))
GESTURE_WEIGHT = float(os.getenv("GESTURE_WEIGHT", 0.75)) # Boosted so gestures trigger alerts

# ── Alert level thresholds ───────────────────────────────────────────────────
THRESHOLD_HIGH   = float(os.getenv("THRESHOLD_HIGH",   0.8))
THRESHOLD_MEDIUM = float(os.getenv("THRESHOLD_MEDIUM", 0.6))
THRESHOLD_LOW    = float(os.getenv("THRESHOLD_LOW",    0.3))

# ── Real-time processing ─────────────────────────────────────────────────────
FRAME_SKIP       = int(os.getenv("FRAME_SKIP", 2))
TARGET_FPS       = int(os.getenv("TARGET_FPS", 30))
POSE_BUFFER_SIZE = int(os.getenv("POSE_BUFFER_SIZE", 30))

# ── Audio ─────────────────────────────────────────────────────────────────────
AUDIO_DB_THRESHOLD    = int(os.getenv("AUDIO_DB_THRESHOLD", 72))
AUDIO_PITCH_THRESHOLD = int(os.getenv("AUDIO_PITCH_THRESHOLD", 300))
AUDIO_CHUNK_SECONDS   = int(os.getenv("AUDIO_CHUNK_SECONDS", 3))
AUDIO_SAMPLE_RATE     = int(os.getenv("AUDIO_SAMPLE_RATE", 16000))

# ── Vosk Offline STT Models ──────────────────────────────────────────────────
VOSK_MODEL_EN = os.path.join(MODELS_DIR, "vosk-model-small-en-us")
VOSK_MODEL_HI = os.path.join(MODELS_DIR, "vosk-model-small-hi")
VOSK_MODEL_TE = os.path.join(MODELS_DIR, "vosk-model-small-te")

# ── Fuzzy keyword matching ───────────────────────────────────────────────────
KEYWORD_FUZZY_THRESHOLD = float(os.getenv("KEYWORD_FUZZY_THRESHOLD", 0.75))
GESTURE_CONFIDENCE_MIN  = float(os.getenv("GESTURE_CONFIDENCE_MIN", 0.6))

# ── Threat Objects (YOLO class names) ────────────────────────────────────────
THREAT_OBJECTS = [
    'knife', 'gun', 'weapon', 'scissors', 'baseball bat',
    'bottle', 'fire', 'smoke',
]

CONTEXT_OBJECTS = ['person', 'car', 'motorcycle', 'bicycle']

# ── Distress Keywords (flat list for audio_keywords fuzzy/phonetic matcher) ──
DISTRESS_KEYWORDS = [
    # English
    'help', 'help me', 'save me', 'emergency', 'police', 'call police',
    'stop', 'leave me', 'let me go', "don't touch me", 'go away',
    'attack', 'rape', 'molest', 'abuse',
    'scream', 'shout', 'harass', 'stalking', 'follow',
    'somebody help', 'please help', 'need help', 'danger',
    'kidnap', 'murder', 'kill', 'weapon', 'gun', 'knife',
    'alone', 'dark', 'unsafe', 'bus stop', 'police station',
    # Telugu
    'kapadandi', 'rakshinchandi', 'vadileyandi', 'oddu',
    'sahayam', 'aapandi',
]

DISTRESS_SOUNDS = ['scream', 'help_call', 'glass_break', 'gunshot', 'siren', 'shout', 'cry', 'yell']

# ── Emergency Gesture Types ──────────────────────────────────────────────────
EMERGENCY_GESTURES = [
    'hands_raised', 'sos_signal', 'arm_waving', 'defensive_posture',
    'head_shaking', 'collapse', 'throat_grab', 'covering_face',
    'pushing_away', 'crossed_arms_x', 'reaching_out',
]

THREAT_ACTIONS_EXTENDED = [
    'fighting', 'assault', 'running', 'falling', 'struggling',
    'chasing', 'blocking', 'aggressive_approach', 'physical_struggle',
    'escape_attempt', 'cornering',
]

# ── Scene analysis thresholds ────────────────────────────────────────────────
LONE_PERSON_THREAT_MULTIPLIER = 1.2
MULTIPLE_PERSONS_THRESHOLD    = 3
FOLLOWING_DISTANCE_THRESHOLD  = 0.3

# ── Multi-language Harassment Keywords (for Vosk audio detector) ─────────────
HARASSMENT_KEYWORDS = {
    "telugu": {
        "raised_voice": [
            "ఆగు", "రా", "ఇక్కడికి రా", "నిల్చో", "కదలకు",
            "అక్కడే ఉండు", "నోరు మూసుకో",
        ],
        "threats": [
            "చంపేస్తా", "వదలను", "పోనివ్వను", "చూసుకో",
            "నీ పని అయిపోయింది", "నిన్ను వదలను",
            "నష్టపోతావు", "పశ్చాత్తాపపడతావు",
        ],
        "stalking": [
            "ఒంటరిగా ఉన్నావా", "ఎక్కడికి వెళ్తున్నావు",
            "నీ ఇల్లు తెలుసు", "నిన్ను చూస్తున్నా", "నిన్ను అనుసరిస్తా",
        ],
        "coercion": [
            "నాతో రా", "వినాలి నువ్వు", "తప్పించుకోలేవు",
            "నా మాట వినాలి", "ఒప్పుకోవాలి",
        ],
        "abusive": ["లంజ", "దొంగముండ", "వెధవ", "పిచ్చిది", "నిర్లజ్జ"],
    },
    "english": {
        "raised_voice": [
            "stop", "come here", "don't move", "hey you",
            "get back here", "shut up", "be quiet", "freeze",
        ],
        "threats": [
            "i'll get you", "you can't escape", "i know where you live",
            "you'll regret this", "i'll hurt you", "you're done",
            "i'll destroy you", "i'll finish you", "watch your back",
        ],
        "stalking": [
            "i've been watching you", "where are you going alone",
            "i'll follow you", "i know your routine", "i'll find you",
        ],
        "coercion": [
            "come with me", "don't say no", "you have no choice",
            "do what i say", "no one will hear you", "i'll force you",
        ],
        "abusive": [
            "bitch", "slut", "whore", "ugly",
            "stupid woman", "disgusting", "worthless", "trash",
        ],
    },
}

# ── High-severity keywords (trigger immediate alert) ─────────────────────────
HIGH_SEVERITY_KEYWORDS = [
    # English high severity
    "i'll hurt you", "i'll kill you", "i'll destroy you", "you can't escape",
    "help", "help me", "save me", "emergency", "police", "call police",
    "rape", "molest", "abuse", "attack", "kidnap", "murder", "chase", "unsafe",
    "harass", "leave me",
    
    # Telugu high severity
    "చంపేస్తా", "నీ పని అయిపోయింది",
    "kapadandi", "rakshinchandi", "vadileyandi", "oddu",
]

# ── Category severity scores ─────────────────────────────────────────────────
CATEGORY_SCORE = {
    "threats":      1.00,
    "coercion":     0.80,
    "abusive":      0.70,
    "stalking":     0.60,
    "raised_voice": 0.40,
}

# ── Language detection map ────────────────────────────────────────────────────
LANG_MAP = {
    "te": "telugu", "en": "english"
}

# ── Upload limits ─────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm", "jpg", "jpeg", "png"}
MAX_UPLOAD_SIZE_MB = 500
