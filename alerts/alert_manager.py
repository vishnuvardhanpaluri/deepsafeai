"""
DeepSafe — Alert Manager
================================
Email (Gmail SMTP) and SMS (Twilio) alert dispatch.
All credentials loaded from .env — no hardcoding.
"""

import os
import sys
import smtplib
import logging
import requests
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


def _get_location_info() -> dict:
    """Get approx location from IP-geolocation. Returns dict with lat, lng, city, etc."""
    try:
        resp = requests.get("http://ip-api.com/json/", timeout=5)
        if resp.ok:
            d = resp.json()
            return {
                "lat": d.get("lat", 0),
                "lng": d.get("lon", 0),
                "city": d.get("city", ""),
                "region": d.get("regionName", ""),
                "country": d.get("country", ""),
            }
    except Exception:
        pass
    return {"lat": 0, "lng": 0, "city": "Unknown", "region": "", "country": ""}


def send_email_alert(incident_data: dict, image_path: str = None, settings=None) -> bool:
    """Send HTML email alert with optional snapshot attachment."""
    gmail_user = config.GMAIL_USER
    gmail_pass = config.GMAIL_PASSWORD
    recipient  = config.RECIPIENT_EMAIL

    if settings:
        recipient = getattr(settings, "recipient_email", "") or recipient

    if not all([gmail_user, gmail_pass, recipient]):
        logger.warning("Email not configured — skipping.")
        return False

    try:
        location = incident_data.get("location")
        # If location is missing or has zero/invalid coords, fallback to IP
        if not location or not location.get("lat") or location.get("lat") == 0:
            location = _get_location_info()

        lat, lng = location.get("lat", 0), location.get("lng", 0)
        maps_url = f"https://maps.google.com/maps?q={lat},{lng}"

        ts = incident_data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        conf = incident_data.get("confidence", 0)
        level = incident_data.get("threat_level", "UNKNOWN")
        desc = incident_data.get("description", "Potential harassment detected")
        ttype = incident_data.get("threat_type", "N/A")

        level_color = {"HIGH": "#e74c3c", "MEDIUM": "#f39c12", "LOW": "#3498db"}.get(level, "#95a5a6")

        html_body = f"""
        <div style="font-family:Arial,sans-serif;max-width:560px;margin:auto;border:2px solid {level_color};border-radius:10px;overflow:hidden;">
          <div style="background:{level_color};color:#fff;padding:15px 20px;">
            <h2 style="margin:0;">🚨 DEEPSAFE SAFETY ALERT — {level}</h2>
          </div>
          <div style="padding:20px;">
            <table style="width:100%;border-collapse:collapse;">
              <tr><td style="padding:6px;font-weight:bold;">Time:</td><td>{ts}</td></tr>
              <tr><td style="padding:6px;font-weight:bold;">Threat Level:</td>
                  <td><span style="color:{level_color};font-weight:bold;">{level}</span></td></tr>
              <tr><td style="padding:6px;font-weight:bold;">Confidence:</td><td>{conf:.0%}</td></tr>
              <tr><td style="padding:6px;font-weight:bold;">Type:</td><td>{ttype}</td></tr>
              <tr><td style="padding:6px;font-weight:bold;">Description:</td><td>{desc}</td></tr>
              <tr><td style="padding:6px;font-weight:bold;">Location:</td>
                  <td>{location.get('city','')}, {location.get('region','')}</td></tr>
              <tr><td style="padding:6px;font-weight:bold;">GPS:</td>
                  <td><a href="{maps_url}">{lat:.5f}, {lng:.5f}</a></td></tr>
            </table>
            <p style="margin-top:14px;">
              <a href="{maps_url}" style="display:inline-block;padding:10px 20px;background:{level_color};color:#fff;border-radius:5px;text-decoration:none;">
                📍 View on Google Maps
              </a>
            </p>
          </div>
          <div style="background:#f0f0f0;padding:10px 20px;font-size:12px;color:#888;">
            DeepSafe Safety &amp; Tracking System – Automated Alert
          </div>
        </div>
        """

        msg = MIMEMultipart()
        msg["From"]    = gmail_user
        msg["To"]      = recipient
        msg["Subject"] = f"🚨 [{level}] DeepSafe Safety Alert – {ts}"
        msg.attach(MIMEText(html_body, "html"))

        # Attach snapshot
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as f:
                img_data = f.read()
            img_part = MIMEImage(img_data, name=os.path.basename(image_path))
            msg.attach(img_part)

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
            server.login(gmail_user, gmail_pass)
            server.sendmail(gmail_user, recipient, msg.as_string())

        logger.info("Email alert sent → %s", recipient)
        return True

    except Exception as exc:
        logger.error("Email failed: %s", exc)
        return False


def send_sms_alert(incident_data: dict, settings=None) -> bool:
    """Send SMS alert via Twilio."""
    sid   = config.TWILIO_ACCOUNT_SID
    token = config.TWILIO_AUTH_TOKEN
    from_ = config.TWILIO_PHONE_NUMBER
    to    = config.RECIPIENT_PHONE

    if settings:
        to = getattr(settings, "recipient_phone", "") or to

    if not all([sid, token, from_, to]):
        logger.warning("Twilio not configured — skipping SMS.")
        return False

    try:
        from twilio.rest import Client
        client = Client(sid, token)

        location = incident_data.get("location", _get_location_info())
        lat, lng  = location.get("lat", 0), location.get("lng", 0)
        maps_url  = f"https://maps.google.com/maps?q={lat},{lng}"
        ts    = incident_data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        level = incident_data.get("threat_level", "UNKNOWN")
        conf  = incident_data.get("confidence", 0)

        body = (
            f"🚨 DEEPSAFE SAFETY ALERT 🚨\n"
            f"Level: {level}\n"
            f"Confidence: {conf:.0%}\n"
            f"Time: {ts}\n"
            f"Location: {location.get('city','')}, {location.get('region','')}\n"
            f"📍 GPS: {maps_url}\n"
            f"— DeepSafe Safety & Tracking System"
        )

        message = client.messages.create(body=body, from_=from_, to=to)
        logger.info("SMS sent → %s (SID=%s)", to, message.sid)
        return True

    except Exception as exc:
        logger.error("SMS failed: %s", exc)
        return False


def trigger_alerts(incident_data: dict, image_path: str = None, settings=None) -> tuple:
    """Dispatch both email and SMS alerts. Returns (email_sent, sms_sent)."""
    e = send_email_alert(incident_data, image_path, settings)
    s = send_sms_alert(incident_data, settings)
    return e, s
