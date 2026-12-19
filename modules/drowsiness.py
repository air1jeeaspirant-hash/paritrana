"""Drowsiness and distracted gaze detection using MediaPipe FaceLandmarker."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2

from utils.events import EventCooldown
from utils.face_metrics import (
    compute_average_ear,
    compute_head_pose_ratios,
    compute_mouth_aspect_ratio,
    draw_face_contours,
)
from utils.models import (
    bgr_to_mp_image,
    create_face_landmarker,
    next_timestamp_ms,
)
from utils.overlay import add_bottom_status_tag, draw_active_alert_badge


class DrowsinessDetector:
    """Monitors eye closure (EAR), yawning (MAR), and head-pose gaze distraction."""

    MODULE_NAME = "drowsiness"

    def __init__(
        self,
        ear_threshold: float = 0.21,
        mar_threshold: float = 0.55,
        yaw_threshold: float = 0.35,
        pitch_down_threshold: float = 0.28,
        pitch_up_threshold: float = -0.15,
        drowsy_seconds: float = 1.5,
        yawn_seconds: float = 1.5,
        distracted_seconds: float = 2.0,
        cooldown_seconds: float = 5.0,
        model_path: str | Path | None = None,
    ) -> None:
        """Initialize the MediaPipe FaceLandmarker drowsiness detector."""
        self.ear_threshold = float(ear_threshold)
        self.mar_threshold = float(mar_threshold)
        self.yaw_threshold = float(yaw_threshold)
        self.pitch_down_threshold = float(pitch_down_threshold)
        self.pitch_up_threshold = float(pitch_up_threshold)

        self.drowsy_seconds = max(0.0, float(drowsy_seconds))
        self.yawn_seconds = max(0.0, float(yawn_seconds))
        self.distracted_seconds = max(0.0, float(distracted_seconds))

        self.event_limiter = EventCooldown(default_cooldown=cooldown_seconds)
        self.landmarker = create_face_landmarker(model_path=model_path, num_faces=1)
        self._last_timestamp_ms = 0

        self._eyes_closed_start: float | None = None
        self._yawn_start: float | None = None
        self._distracted_start: float | None = None

    def _update_condition_timer(
        self,
        is_active: bool,
        start_time: float | None,
        required_seconds: float,
        now: float,
    ) -> tuple[float | None, bool, float]:
        """Update start timestamp and return ``(new_start, triggered, elapsed)``."""
        if not is_active:
            return None, False, 0.0
        if start_time is None:
            start_time = now
        elapsed = now - start_time
        return start_time, elapsed >= required_seconds, elapsed

    def process(self, frame: Any) -> tuple[Any, list[dict[str, Any]]]:
        """Analyze facial landmarks, draw contours/metrics, and emit alerts."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return frame, []

        annotated_frame = frame.copy()
        height, width = annotated_frame.shape[:2]

        self._last_timestamp_ms = next_timestamp_ms(self._last_timestamp_ms)
        mp_image = bgr_to_mp_image(frame)
        result = self.landmarker.detect_for_video(mp_image, self._last_timestamp_ms)

        events: list[dict[str, Any]] = []
        bottom_tag = "EAR: -- | MAR: --"
        bottom_color = (180, 180, 180)
        active_labels: list[str] = []

        landmarks = result.face_landmarks[0] if result.face_landmarks else None
        if landmarks is None:
            self._eyes_closed_start = None
            self._yawn_start = None
            self._distracted_start = None
        else:
            now = time.monotonic()
            ear = compute_average_ear(landmarks, width, height)
            mar = compute_mouth_aspect_ratio(landmarks, width, height)
            yaw_ratio, pitch_ratio = compute_head_pose_ratios(landmarks)

            eyes_closed = ear < self.ear_threshold
            yawning = mar > self.mar_threshold
            looking_away = (
                abs(yaw_ratio) >= self.yaw_threshold
                or pitch_ratio > self.pitch_down_threshold
                or pitch_ratio < self.pitch_up_threshold
            )

            self._eyes_closed_start, eyes_triggered, _ = self._update_condition_timer(
                eyes_closed, self._eyes_closed_start, self.drowsy_seconds, now
            )
            self._yawn_start, yawn_triggered, _ = self._update_condition_timer(
                yawning, self._yawn_start, self.yawn_seconds, now
            )
            self._distracted_start, gaze_triggered, _ = self._update_condition_timer(
                looking_away, self._distracted_start, self.distracted_seconds, now
            )

            if eyes_triggered:
                active_labels.append("DROWSY EYES")
                conf = min(
                    1.0, max(0.5, 1.0 - (ear / max(self.ear_threshold, 1e-6)) * 0.5)
                )
                event = self.event_limiter.emit(
                    module=self.MODULE_NAME,
                    event="drowsy_eyes",
                    confidence=conf,
                )
                if event is not None:
                    events.append(event)

            if yawn_triggered:
                active_labels.append("YAWNING")
                conf = min(
                    1.0, max(0.5, (mar / max(self.mar_threshold, 1e-6)) * 0.8)
                )
                event = self.event_limiter.emit(
                    module=self.MODULE_NAME,
                    event="yawning",
                    confidence=conf,
                )
                if event is not None:
                    events.append(event)

            if gaze_triggered:
                active_labels.append("LOOKING AWAY")
                yaw_scale = abs(yaw_ratio) / max(self.yaw_threshold, 1e-6)
                pitch_scale = max(
                    pitch_ratio / max(self.pitch_down_threshold, 1e-6),
                    abs(pitch_ratio) / max(abs(self.pitch_up_threshold), 1e-6),
                )
                conf = min(1.0, max(0.5, max(yaw_scale, pitch_scale) * 0.75))
                event = self.event_limiter.emit(
                    module=self.MODULE_NAME,
                    event="distracted_gaze",
                    confidence=conf,
                )
                if event is not None:
                    events.append(event)

            bottom_tag = f"EAR: {ear:.2f} | MAR: {mar:.2f}"
            if active_labels:
                bottom_color = (0, 120, 255)
            elif eyes_closed or yawning or looking_away:
                bottom_color = (0, 200, 255)
            else:
                bottom_color = (180, 255, 180)

            eye_color = (0, 0, 255) if eyes_closed else (0, 220, 0)
            mouth_color = (0, 0, 255) if yawning else (255, 200, 0)
            draw_face_contours(
                annotated_frame,
                landmarks,
                width,
                height,
                eye_color=eye_color,
                mouth_color=mouth_color,
            )

        add_bottom_status_tag(annotated_frame, self.MODULE_NAME, bottom_tag, bottom_color)
        if active_labels:
            draw_active_alert_badge(
                annotated_frame, f"ALERT: {' + '.join(active_labels)}"
            )

        return annotated_frame, events

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
