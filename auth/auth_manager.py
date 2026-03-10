"""
WomenSafetyAI — Auth Manager
================================
Bcrypt password hashing + JWT token-based authentication.
"""

import os
import sys
import hashlib
import hmac
import base64
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


# ── Password Hashing (bcrypt with fallback to PBKDF2) ────────────────────────

try:
    import bcrypt
    BCRYPT_AVAILABLE = True
except ImportError:
    BCRYPT_AVAILABLE = False

def hash_password(password: str) -> str:
    """Hash a password using bcrypt (preferred) or PBKDF2 fallback."""
    if BCRYPT_AVAILABLE:
        return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    else:
        # PBKDF2 fallback
        salt = os.urandom(16)
        dk = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, 200_000)
        return base64.b64encode(salt + dk).decode()


def verify_password(password: str, hashed: str) -> bool:
    """Verify a password against its hash."""
    if BCRYPT_AVAILABLE:
        try:
            return bcrypt.checkpw(password.encode(), hashed.encode())
        except Exception:
            return False
    else:
        try:
            raw = base64.b64decode(hashed.encode())
            salt = raw[:16]
            stored_dk = raw[16:]
            test_dk = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, 200_000)
            return hmac.compare_digest(stored_dk, test_dk)
        except Exception:
            return False


# ── JWT Token Management ─────────────────────────────────────────────────────

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode()


def _b64url_decode(s: str) -> bytes:
    s += '=' * (4 - len(s) % 4)
    return base64.urlsafe_b64decode(s)


def create_token(user_id: str, email: str, role: str = "user", name: str = "") -> str:
    """Create a HS256 JWT token."""
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub":   user_id,
        "email": email,
        "role":  role,
        "name":  name,
        "iat":   int(time.time()),
        "exp":   int(time.time()) + config.JWT_EXPIRE_HOURS * 3600,
    }

    h_enc = _b64url_encode(json.dumps(header).encode())
    p_enc = _b64url_encode(json.dumps(payload).encode())
    signing_input = f"{h_enc}.{p_enc}"

    sig = hmac.new(config.SECRET_KEY.encode(), signing_input.encode(), hashlib.sha256).digest()
    s_enc = _b64url_encode(sig)

    return f"{h_enc}.{p_enc}.{s_enc}"


def decode_token(token: str) -> Optional[dict]:
    """Decode + verify a HS256 JWT token. Returns payload or None."""
    try:
        parts = token.split('.')
        if len(parts) != 3:
            return None

        h_enc, p_enc, s_enc = parts
        signing_input = f"{h_enc}.{p_enc}"
        sig = hmac.new(config.SECRET_KEY.encode(), signing_input.encode(), hashlib.sha256).digest()
        expected_sig = _b64url_encode(sig)

        if not hmac.compare_digest(expected_sig, s_enc):
            return None

        payload = json.loads(_b64url_decode(p_enc))

        if payload.get("exp", 0) < time.time():
            return None

        return payload
    except Exception:
        return None
