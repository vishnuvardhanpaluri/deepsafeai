"""
WomenSafetyAI — Audio Keyword Matching
=========================================
Fuzzy + phonetic (Soundex) matching for distress keyword detection.
Zero external dependencies — uses only stdlib difflib.
"""

from difflib import SequenceMatcher
from typing import Dict, Any, List

# ── Soundex ──────────────────────────────────────────────────────────────────
_SOUNDEX_MAP = {
    'B': '1', 'F': '1', 'P': '1', 'V': '1',
    'C': '2', 'G': '2', 'J': '2', 'K': '2', 'Q': '2', 'S': '2', 'X': '2', 'Z': '2',
    'D': '3', 'T': '3',
    'L': '4',
    'M': '5', 'N': '5',
    'R': '6',
}


def soundex(word: str) -> str:
    """Return the 4-character Soundex code for *word*."""
    word = word.upper().strip()
    if not word or not word[0].isalpha():
        return "Z000"

    code = word[0]
    prev = _SOUNDEX_MAP.get(word[0], '0')

    for ch in word[1:]:
        digit = _SOUNDEX_MAP.get(ch, '0')
        if digit != '0' and digit != prev:
            code += digit
            if len(code) == 4:
                break
        prev = digit if digit != '0' else prev

    return (code + '000')[:4]


# ── Fuzzy / Phonetic matcher ─────────────────────────────────────────────────

def _fuzzy_score(word: str, keyword: str) -> float:
    """SequenceMatcher ratio between two strings (0.0 – 1.0)."""
    return SequenceMatcher(None, word.lower(), keyword.lower()).ratio()


def _phonetic_match(word: str, keyword: str) -> bool:
    """True when two single words share the same Soundex code."""
    if len(word) < 2 or len(keyword) < 2:
        return False
    return soundex(word) == soundex(keyword)


def match_distress_keywords(
    transcript: str,
    keywords: List[str],
    fuzzy_threshold: float = 0.75,
) -> Dict[str, Any]:
    """
    Match *transcript* against *keywords* using three strategies:
      1. Exact substring
      2. Fuzzy (SequenceMatcher >= threshold)
      3. Phonetic (Soundex codes identical)

    Returns dict: detected, keyword, confidence, method, all_matches
    """
    text_lower = transcript.lower().strip()
    if not text_lower:
        return {"detected": False, "keyword": None, "confidence": 0.0,
                "method": None, "all_matches": []}

    words = text_lower.split()
    matches: List[Dict[str, Any]] = []

    for kw in keywords:
        kw_lower = kw.lower()

        # 1. Exact substring
        if kw_lower in text_lower:
            matches.append({"keyword": kw, "confidence": 0.97, "method": "exact"})
            continue

        kw_words = kw_lower.split()
        if len(kw_words) > 1:
            # 2. Multi-word phrase fuzzy
            for i in range(len(words) - len(kw_words) + 1):
                window = ' '.join(words[i:i + len(kw_words)])
                score = _fuzzy_score(window, kw_lower)
                if score >= fuzzy_threshold:
                    matches.append({
                        "keyword": kw,
                        "confidence": round(min(score, 0.93), 3),
                        "method": "fuzzy",
                    })
                    break
        else:
            # 3. Single-word fuzzy + phonetic
            for w in words:
                score = _fuzzy_score(w, kw_lower)
                if score >= fuzzy_threshold:
                    matches.append({
                        "keyword": kw,
                        "confidence": round(min(score, 0.93), 3),
                        "method": "fuzzy",
                    })
                    break
                if _phonetic_match(w, kw_lower):
                    matches.append({
                        "keyword": kw,
                        "confidence": 0.78,
                        "method": "phonetic",
                    })
                    break

    if not matches:
        return {"detected": False, "keyword": None, "confidence": 0.0,
                "method": None, "all_matches": []}

    best = max(matches, key=lambda m: m["confidence"])
    return {
        "detected":    True,
        "keyword":     best["keyword"],
        "confidence":  best["confidence"],
        "method":      best["method"],
        "all_matches": matches,
    }
