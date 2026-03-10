"""
WomenSafetyAI — Database Models
=================================
SQLAlchemy models for users, incidents, evidence, cameras, and settings.
"""

import os
import uuid
from datetime import datetime

from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    DateTime, Text, Boolean, ForeignKey,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

import config

engine = create_engine(config.DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ── User ──────────────────────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id              = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name            = Column(String(100), nullable=False)
    email           = Column(String(256), unique=True, nullable=False)
    password_hash   = Column(String(256), nullable=False)
    phone           = Column(String(50), nullable=True)
    role            = Column(String(20), default="user")  # user / admin / police
    emergency_contact_name  = Column(String(100), nullable=True)
    emergency_contact_phone = Column(String(50), nullable=True)
    is_active       = Column(Boolean, default=True)
    created_at      = Column(DateTime, default=datetime.now)
    last_login      = Column(DateTime, nullable=True)

    def to_dict(self):
        return {
            "id":    self.id,
            "name":  self.name,
            "email": self.email,
            "phone": self.phone,
            "role":  self.role,
            "emergency_contact": {
                "name":  self.emergency_contact_name,
                "phone": self.emergency_contact_phone,
            },
            "is_active":  self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


# ── Incident ─────────────────────────────────────────────────────────────────
class Incident(Base):
    __tablename__ = "incidents"

    id               = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp        = Column(DateTime, default=datetime.now, nullable=False)
    threat_level     = Column(String(20), default="LOW")
    confidence       = Column(Float, nullable=False)
    threat_type      = Column(String(100), nullable=True)

    # Location (GPS)
    location_lat     = Column(Float, nullable=True)
    location_lng     = Column(Float, nullable=True)
    location_name    = Column(String(200), nullable=True)

    # Source
    camera_id        = Column(String(50), default="webcam-01")
    source_type      = Column(String(20), default="video")

    # Detection breakdown
    video_confidence  = Column(Float, default=0)
    audio_confidence  = Column(Float, default=0)
    action_confidence = Column(Float, default=0)
    detected_objects  = Column(Text, nullable=True)
    detected_action   = Column(String(50), nullable=True)
    detected_audio    = Column(String(100), nullable=True)
    description       = Column(Text, nullable=True)
    image_path        = Column(String(512), nullable=True)

    # Status
    status       = Column(String(20), default="ACTIVE")
    resolved_at  = Column(DateTime, nullable=True)
    notes        = Column(Text, nullable=True)

    # Alert dispatch
    email_sent   = Column(Boolean, default=False)
    sms_sent     = Column(Boolean, default=False)

    # Evidence relationship
    evidence = relationship("Evidence", back_populates="incident", lazy="dynamic")

    def to_dict(self):
        return {
            "id":           self.id,
            "timestamp":    self.timestamp.isoformat() if self.timestamp else None,
            "threat_level": self.threat_level,
            "confidence":   self.confidence,
            "threat_type":  self.threat_type,
            "location": {
                "lat":  self.location_lat,
                "lng":  self.location_lng,
                "name": self.location_name,
            },
            "camera_id":    self.camera_id,
            "source_type":  self.source_type,
            "detection": {
                "video_confidence":  self.video_confidence,
                "audio_confidence":  self.audio_confidence,
                "action_confidence": self.action_confidence,
                "objects":  self.detected_objects,
                "action":   self.detected_action,
                "audio":    self.detected_audio,
            },
            "description":  self.description,
            "image_path":   self.image_path,
            "status":       self.status,
            "resolved_at":  self.resolved_at.isoformat() if self.resolved_at else None,
            "notes":        self.notes,
            "email_sent":   self.email_sent,
            "sms_sent":     self.sms_sent,
        }


# ── Evidence ──────────────────────────────────────────────────────────────────
class Evidence(Base):
    __tablename__ = "evidence"

    id             = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    incident_id    = Column(String(36), ForeignKey("incidents.id"), nullable=False)
    timestamp      = Column(DateTime, default=datetime.now)
    file_type      = Column(String(20))
    file_path      = Column(String(500))
    file_size      = Column(Integer, nullable=True)
    mime_type      = Column(String(50), nullable=True)
    thumbnail_path = Column(String(500), nullable=True)
    metadata_json  = Column(Text, nullable=True)

    incident = relationship("Incident", back_populates="evidence")

    def to_dict(self):
        return {
            "id":          self.id,
            "incident_id": self.incident_id,
            "timestamp":   self.timestamp.isoformat() if self.timestamp else None,
            "file_type":   self.file_type,
            "file_path":   self.file_path,
            "file_size":   self.file_size,
            "mime_type":   self.mime_type,
        }


# ── Camera ────────────────────────────────────────────────────────────────────
class Camera(Base):
    __tablename__ = "cameras"

    id            = Column(String(50), primary_key=True)
    name          = Column(String(100))
    source_url    = Column(String(500))
    location_name = Column(String(200), nullable=True)
    location_lat  = Column(Float, nullable=True)
    location_lng  = Column(Float, nullable=True)
    is_active     = Column(Boolean, default=True)
    created_at    = Column(DateTime, default=datetime.now)

    def to_dict(self):
        return {
            "id":       self.id,
            "name":     self.name,
            "source_url": self.source_url,
            "location": {"name": self.location_name, "lat": self.location_lat, "lng": self.location_lng},
            "is_active": self.is_active,
        }


# ── Alert Settings ────────────────────────────────────────────────────────────
class AlertSettings(Base):
    __tablename__ = "alert_settings"

    id               = Column(Integer, primary_key=True)
    email_enabled    = Column(Boolean, default=True)
    sms_enabled      = Column(Boolean, default=True)
    threshold        = Column(Float, default=0.60)
    recipient_email  = Column(String(256), default="")
    recipient_phone  = Column(String(50), default="")

    @classmethod
    def get(cls, session):
        settings = session.query(cls).first()
        if not settings:
            settings = cls(
                recipient_email=config.RECIPIENT_EMAIL,
                recipient_phone=config.RECIPIENT_PHONE,
            )
            session.add(settings)
            session.commit()
        return settings


# ── Helpers ───────────────────────────────────────────────────────────────────
def init_database():
    Base.metadata.create_all(bind=engine)
    print("[OK] Database initialised")


def get_session():
    return SessionLocal()


if __name__ == "__main__":
    init_database()
