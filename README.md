# Paritrana — Local Real-Time Computer Vision Safety & Assisted-Living System

**Paritrana** is an offline, privacy-first computer-vision safety and assisted-living dashboard built in Python. Using a single standard webcam or uploaded video feed, it runs up to **five independent safety modules** simultaneously on a local laptop—detecting falls, driver drowsiness, poor posture, overcrowding, and enabling hands-free facial-gesture communication—while delivering real-time visual overlays, standardized JSON logs, and actionable spoken voice alerts.

> **100% Local & Privacy-First:** All video processing, inference, logging, and text-to-speech run locally on your machine. No cloud APIs, no external servers, and no video data leaves the device.

---

## Key Features

* **Five Independent Vision Modules:** Fall Detection, Accessibility Communication, Drowsiness Detection, Crowd Monitoring, and Posture Monitoring—each toggleable on the fly.
* **One-Click Environment Presets:** Automatically configure the right combination of modules for **Hospital / Care**, **Vehicle / Driver**, **Public Space**, or **Custom** setups.
* **Non-Blocking Actionable Voice Alerts:** Uses offline text-to-speech (`pyttsx3`) and warning beeps (`winsound` with cross-platform fallback) on a dedicated background worker thread so audio never freezes the video feed.
* **Unified JSON Event Pipeline & Export:** Every module emits a standardized JSON event gated by a configurable cooldown timer (default `5.0s`) to prevent alert spam. All events are logged live and exportable as `paritrana_alert_log.json`.
* **Clean HUD Overlay:** Displays lightweight bounding boxes, pose skeletons, and eye/mouth contours with a compact bottom status bar; a prominent red alert badge only appears when an event actively fires.
* **Flexible Video Input:** Supports both live webcams and uploaded test video files.

---

## The Five Safety Modules

| Module | Use Case | Underlying Model | Detection Logic & Thresholds |
|---|---|---|---|
| **Fall Detection** | Elderly care & hospital monitoring | MediaPipe `PoseLandmarker` | 3-stage check: sudden normalized hip vertical drop (`>= 0.15` within `1.5s`), horizontal torso angle (`<= 35°`), and post-drop stillness (`>= 2.0s`). |
| **Accessibility Communication** | Hands-free speech for motor-impaired users | MediaPipe `FaceLandmarker` | Maps intentional facial gestures to spoken phrases: **Double Blink** (2 blinks in `1.2s`) → *"Need Water"*, **Long Blink** (`1.0–2.0s`) → *"Need Help"*, **Wide Mouth Open** (`>= 1.0s`) → *"In Pain"*. |
| **Drowsiness Detection** | Driver fatigue & distraction warning | MediaPipe `FaceLandmarker` | Tracks Eye Aspect Ratio (`EAR < 0.21` for `>= 1.5s`), Mouth Aspect Ratio (`MAR > 0.55` for `>= 1.5s` yawning), and head-pose yaw/pitch (`>= 2.0s` distracted gaze). |
| **Crowd Monitoring** | Public spaces, halls & campus safety | Ultralytics `YOLOv8n` | Detects `person` class (`classes=[0]`) per frame and triggers an overcrowding alert when the count exceeds a configurable sidebar threshold. |
| **Posture Monitoring** | Desk ergonomics & long-distance driving | MediaPipe `PoseLandmarker` | Measures ear-shoulder-hip slouch angle on the higher-visibility side and alerts when slouching (`>= 25°`) persists for `>= 3.0s`. |

---

## Environment Presets

Switch modes in one click from the Streamlit sidebar (manually toggling any checkbox automatically switches back to **Custom**):

* **Hospital / Care:** Fall Detection + Accessibility Communication
* **Vehicle / Driver:** Drowsiness Detection + Posture Monitoring
* **Public Space:** Crowd Monitoring + Fall Detection
* **Custom:** Manual selection of any combination of modules

---

## System Architecture

```text
Webcam / Uploaded Video
         │
         ▼
   OpenCV Capture
         │
         ▼
 Enabled Vision Modules (MediaPipe Pose/Face + YOLOv8n)
   └─ Rule-based temporal filtering (duration thresholds)
         │
         ▼
 Standardized JSON Events + EventCooldown (5s per module/event)
         │
         ├──────────────────────────────┐
         ▼                              ▼
 Streamlit Dashboard            Threaded AlertManager
 • Annotated live HUD           • Background daemon queue
 • Live event table             • Offline pyttsx3 voice instructions
 • JSON log export              • Warning beeps (winsound / fallback)
```

### Standardized Event Schema
Every module strictly follows the interface `annotated_frame, events = module.process(frame)` and outputs events in this format:

```json
{
  "module": "fall",
  "event": "fall_detected",
  "confidence": 0.95,
  "timestamp": "2026-12-19T14:30:00.123456"
}
```

---

## Tech Stack

* **Language:** Python 3.12
* **Computer Vision & Models:** OpenCV (`opencv-python`), MediaPipe Tasks API (`PoseLandmarker` & `FaceLandmarker`), Ultralytics `YOLOv8n`
* **Dashboard UI:** Streamlit
* **Audio Engine:** `pyttsx3` (offline TTS), `winsound` (Windows beep with terminal bell fallback), Python `threading` & `queue`

---

## Project Structure

```text
paritrana/
├── app.py                  # Streamlit dashboard, environment presets & main loop
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes venv/, models/, sample_videos/, and logs
├── models/                 # Auto-downloaded yolov8n.pt & MediaPipe .task models
├── sample_videos/          # Optional test clips for offline validation
├── utils/
│   ├── events.py           # Standardized event formatter & EventCooldown manager
│   ├── models.py           # Auto-download & loader for MediaPipe .task files
│   ├── face_metrics.py     # Shared EAR, MAR, head-pose & contour drawing helpers
│   └── alerts.py           # Non-blocking threaded AlertManager (pyttsx3 + beep)
└── modules/
    ├── crowd.py            # CrowdMonitor (YOLOv8n)
    ├── posture.py          # PostureMonitor (MediaPipe PoseLandmarker)
    ├── fall.py             # FallDetector (MediaPipe PoseLandmarker)
    ├── drowsiness.py       # DrowsinessDetector (MediaPipe FaceLandmarker)
    └── accessibility.py    # AccessibilityCommunicator (MediaPipe FaceLandmarker)
```

---

## Installation & Setup (Windows)

1. **Clone the repository:**
   ```powershell
   git clone [https://github.com/air1jeeaspirant-hash/paritrana.git](https://github.com/air1jeeaspirant-hash/paritrana.git)
   cd paritrana
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Run the dashboard:**
   ```powershell
   .\venv\Scripts\streamlit.exe run app.py
   ```

> **First-Run Note:** `yolov8n.pt`, `pose_landmarker_lite.task`, and `face_landmarker.task` are automatically downloaded into the `models/` folder on first launch. Ensure an internet connection is available for that initial setup; afterwards, the app runs completely offline.

---

## Limitations & Future Scope

### Current Limitations
* Paritrana is a **working local prototype** built and tested on live webcams and sample videos—it is **not a certified medical, automotive, or industrial safety product**.
* Detection accuracy depends on camera angle, lighting conditions, and clear visibility of key facial or body landmarks.

### Future Scope
* **Edge Deployment:** Porting to low-cost edge hardware such as a Raspberry Pi 5 for dedicated standalone monitoring.
* **Remote Caregiver Notifications:** Optional SMS, WhatsApp, or email alerts when critical events (like falls) occur.
* **Low-Light Support:** Integration with infrared (IR) / night-vision cameras for nighttime elderly care and night driving.

---

## Contributors
* **Nitin Raj**
* **Pranjal Rane**
* **Rishav Tivari**
