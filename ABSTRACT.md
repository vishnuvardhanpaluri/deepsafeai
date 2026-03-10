# Project Abstract: DeepSafe / WomenSafetyAI

**DeepSafe (WomenSafetyAI)** is an advanced, multimodal AI-powered surveillance and personal safety system designed for real-time threat detection and automated incident response. The system continuously analyzes both live video and audio streams to identify scenarios of harassment, distress, or physical danger, computing a unified threat score without the need for manual SOS triggers.

### Core Capabilities and Architecture:

1. **Multimodal Threat Detection:**
   - **Video & Computer Vision:** Utilizes state-of-the-art models like **YOLOv8** for real-time object detection (identifying weapons such as knives, guns, or bats) and **Mediapipe** for advanced pose and skeleton analysis. It recognizes threatening physical actions (e.g., struggling, chasing) as well as specific SOS and emergency hand gestures (e.g., crossed arms, defensive postures).
   - **Audio & Speech Processing:** Integrates **Vosk** for offline, privacy-preserving Speech-to-Text (STT). It actively listens for distress sounds (screams, glass breaking) and performs fuzzy phonetic keyword matching for distress and harassment phrases across multiple regional languages (primarily English and Telugu).

2. **Real-Time Processing Engine:**
   - Built on a high-performance **FastAPI** backend, the system ingests data using bidirectional **WebSockets** for both local webcam feeds and external IP Camera streams. It streams real-time telemetry, annotated video frames, and transcriptions via **Server-Sent Events (SSE)**.
   - The **Threat Fusion Engine** aggregates data from visual actions, detected objects, gestures, and audio context using configurable weights to compute a highly accurate, unified threat score (0.0 to 1.0) and threat level (LOW, MEDIUM, HIGH).

3. **Automated Incident Management & Response:**
   - When the computed threat score exceeds a critical threshold, the system immediately registers an incident in its **SQLite** database, saving crucial evidence such as timestamps, GPS coordinates, threat breakdown, and image snapshots.
   - An **Alert Manager** automatically dispatches emergency notifications containing the location and incident details via **SMS (Twilio)** and **Email (SMTP)** to preset emergency contacts or authorities.

4. **Comprehensive Dashboard & API:**
   - The platform includes a secure, JWT-authenticated RESTful API and an interactive web dashboard for monitoring live feeds, reviewing incident history and evidence, and managing system configurations (e.g., alert thresholds, active modules, and recipient contacts).

In summary, DeepSafe operates as a proactive, automated guardian. By fusing computer vision, natural language processing, and real-time communication protocols, it ensures rapid and autonomous response during potential safety emergencies, bridging the gap between passive surveillance and active physical security.
