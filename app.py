"""Paritrana — Local Computer-Vision Safety Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

import cv2
import streamlit as st

from modules.accessibility import AccessibilityCommunicator
from modules.crowd import CrowdMonitor
from modules.drowsiness import DrowsinessDetector
from modules.fall import FallDetector
from modules.posture import PostureMonitor
from utils.alerts import AlertManager

MAX_ALERT_LOG = 50

MODULE_KEYS = (
    "mod_crowd",
    "mod_posture",
    "mod_fall",
    "mod_drowsiness",
    "mod_accessibility",
)

ENVIRONMENT_PRESETS: dict[str, dict[str, bool]] = {
    "Hospital / Care": {
        "mod_crowd": False,
        "mod_posture": False,
        "mod_fall": True,
        "mod_drowsiness": False,
        "mod_accessibility": True,
    },
    "Vehicle / Driver": {
        "mod_crowd": False,
        "mod_posture": True,
        "mod_fall": False,
        "mod_drowsiness": True,
        "mod_accessibility": False,
    },
    "Public Space": {
        "mod_crowd": True,
        "mod_posture": False,
        "mod_fall": True,
        "mod_drowsiness": False,
        "mod_accessibility": False,
    },
}


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "running": False,
        "alert_log": [],
        "env_preset": "Custom",
        "mod_crowd": True,
        "mod_posture": False,
        "mod_fall": False,
        "mod_drowsiness": False,
        "mod_accessibility": False,
        "enable_audio": True,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_preset() -> None:
    preset = st.session_state.env_preset
    if preset in ENVIRONMENT_PRESETS:
        for mod_key, enabled in ENVIRONMENT_PRESETS[preset].items():
            st.session_state[mod_key] = enabled


def _on_module_toggle() -> None:
    preset = st.session_state.env_preset
    if preset == "Custom":
        return
    expected = ENVIRONMENT_PRESETS.get(preset, {})
    if any(st.session_state[k] != expected.get(k, False) for k in MODULE_KEYS):
        st.session_state.env_preset = "Custom"


def _start_stream() -> None:
    st.session_state.running = True


def _stop_stream() -> None:
    st.session_state.running = False


def _clear_alerts() -> None:
    st.session_state.alert_log = []


@st.cache_resource
def _load_crowd_monitor() -> CrowdMonitor:
    return CrowdMonitor()


@st.cache_resource
def _load_posture_monitor() -> PostureMonitor:
    return PostureMonitor()


@st.cache_resource
def _load_fall_detector() -> FallDetector:
    return FallDetector()


@st.cache_resource
def _load_drowsiness_detector() -> DrowsinessDetector:
    return DrowsinessDetector()


@st.cache_resource
def _load_accessibility_communicator() -> AccessibilityCommunicator:
    return AccessibilityCommunicator()


@st.cache_resource
def _load_alert_manager() -> AlertManager:
    return AlertManager()


def _render_alert_log(placeholder: Any) -> None:
    if st.session_state.alert_log:
        placeholder.json(st.session_state.alert_log)
    else:
        placeholder.info("No safety alerts triggered yet.")


def main() -> None:
    st.set_page_config(page_title="Paritrana Safety Dashboard", layout="wide")
    _init_session_state()

    st.title("Paritrana — Safety Monitoring Dashboard")
    st.caption(
        "Local computer-vision safety monitoring "
        "(Crowd, Posture, Fall, Drowsiness, Accessibility)"
    )

    # Sidebar: Environment Preset & Active Modules
    st.sidebar.header("Environment Preset")
    st.sidebar.selectbox(
        "Select environment preset",
        options=("Custom", "Hospital / Care", "Vehicle / Driver", "Public Space"),
        key="env_preset",
        on_change=_apply_preset,
    )

    st.sidebar.header("Active Modules")
    enable_crowd = st.sidebar.checkbox(
        "Crowd Monitoring", key="mod_crowd", on_change=_on_module_toggle
    )
    enable_posture = st.sidebar.checkbox(
        "Posture Monitoring", key="mod_posture", on_change=_on_module_toggle
    )
    enable_fall = st.sidebar.checkbox(
        "Fall Detection", key="mod_fall", on_change=_on_module_toggle
    )
    enable_drowsiness = st.sidebar.checkbox(
        "Drowsiness Detection", key="mod_drowsiness", on_change=_on_module_toggle
    )
    enable_accessibility = st.sidebar.checkbox(
        "Accessibility", key="mod_accessibility", on_change=_on_module_toggle
    )

    st.sidebar.divider()
    st.sidebar.header("Configuration")
    enable_audio = st.sidebar.toggle("Enable audio alerts", key="enable_audio")
    source_type = st.sidebar.radio("Input Source", ("Webcam", "Upload Video"))

    uploaded_file = None
    if source_type == "Upload Video":
        uploaded_file = st.sidebar.file_uploader(
            "Select a video file",
            type=["mp4", "avi", "mov", "mkv"],
        )

    crowd_threshold = st.sidebar.slider(
        "Crowd Threshold (max people)",
        min_value=1,
        max_value=50,
        value=5,
        step=1,
        disabled=not enable_crowd,
    )

    st.sidebar.divider()
    col_start, col_stop = st.sidebar.columns(2)
    col_start.button(
        "Start",
        on_click=_start_stream,
        disabled=st.session_state.running,
        width="stretch",
    )
    col_stop.button(
        "Stop",
        on_click=_stop_stream,
        disabled=not st.session_state.running,
        width="stretch",
    )
    st.sidebar.button("Clear Alert Log", on_click=_clear_alerts, width="stretch")

    # Main layout
    feed_col, log_col = st.columns([2, 1])

    with feed_col:
        st.subheader("Live Video Feed")
        status_placeholder = st.empty()
        frame_placeholder = st.empty()

    with log_col:
        st.subheader("Live Alert Log")
        alert_placeholder = st.empty()
        _render_alert_log(alert_placeholder)
        st.download_button(
            label="Download Alert Log (JSON)",
            data=json.dumps(st.session_state.alert_log, indent=2),
            file_name="paritrana_alert_log.json",
            mime="application/json",
            disabled=not bool(st.session_state.alert_log),
            width="stretch",
            key="download_alert_log",
        )

    if not st.session_state.running:
        status_placeholder.info("Stream stopped. Click Start in the sidebar to begin.")
        return

    if source_type == "Upload Video" and uploaded_file is None:
        st.session_state.running = False
        status_placeholder.warning("Please upload a video file before clicking Start.")
        return

    alert_manager = _load_alert_manager()
    active_monitors: list[Any] = []
    with st.spinner("Loading enabled vision models..."):
        if enable_crowd:
            crowd_monitor = _load_crowd_monitor()
            crowd_monitor.threshold = crowd_threshold
            active_monitors.append(crowd_monitor)
        if enable_posture:
            active_monitors.append(_load_posture_monitor())
        if enable_fall:
            active_monitors.append(_load_fall_detector())
        if enable_drowsiness:
            active_monitors.append(_load_drowsiness_detector())
        if enable_accessibility:
            active_monitors.append(_load_accessibility_communicator())

    temp_video_path: Path | None = None
    cap: cv2.VideoCapture | None = None

    try:
        if source_type == "Webcam":
            cap = cv2.VideoCapture(0)
        else:
            suffix = Path(uploaded_file.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                temp_video_path = Path(tmp_file.name)
            cap = cv2.VideoCapture(str(temp_video_path))

        if cap is None or not cap.isOpened():
            st.session_state.running = False
            status_placeholder.error("Unable to open the selected video source.")
            return

        enabled_names = [
            name
            for name, flag in (
                ("Crowd", enable_crowd),
                ("Posture", enable_posture),
                ("Fall", enable_fall),
                ("Drowsiness", enable_drowsiness),
                ("Accessibility", enable_accessibility),
            )
            if flag
        ]
        active_label = ", ".join(enabled_names) if enabled_names else "None (Raw Feed)"
        status_placeholder.success(
            f"Monitoring active — Source: {source_type} | Modules: {active_label}"
        )

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.session_state.running = False
                if source_type == "Upload Video":
                    status_placeholder.info("Finished processing uploaded video.")
                else:
                    status_placeholder.warning("Webcam stream ended or failed to read frame.")
                break

            annotated_frame = frame
            frame_events: list[dict[str, Any]] = []
            for monitor in active_monitors:
                annotated_frame, events = monitor.process(annotated_frame)
                if events:
                    frame_events.extend(events)

            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(
                rgb_frame,
                channels="RGB",
                width="stretch",
                alt="Live annotated safety monitoring feed",
            )

            if frame_events:
                for event in frame_events:
                    st.session_state.alert_log.insert(0, event)
                    alert_manager.handle_event(event, enable_audio=enable_audio)
                st.session_state.alert_log = st.session_state.alert_log[:MAX_ALERT_LOG]
                _render_alert_log(alert_placeholder)
    finally:
        if cap is not None:
            cap.release()
        if temp_video_path is not None and temp_video_path.exists():
            temp_video_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
