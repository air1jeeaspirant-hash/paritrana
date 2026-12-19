"""Posture monitoring vision module using MediaPipe PoseLandmarker."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import cv2
from mediapipe.tasks.python.vision import PoseLandmark

from utils.events import EventCooldown
from utils.models import (
    bgr_to_mp_image,
    create_pose_landmarker,
    landmark_visibility,
    next_timestamp_ms,
)
from utils.overlay import add_bottom_status_tag, draw_active_alert_badge


def _compute_slouch_angle(
    ear: tuple[float, float],
    shoulder: tuple[float, float],
    hip: tuple[float, float],
) -> float:
    """Return neck/shoulder slouch angle in degrees (0 = upright, larger = slouched)."""
    v_neck = (ear[0] - shoulder[0], ear[1] - shoulder[1])
    v_torso = (hip[0] - shoulder[0], hip[1] - shoulder[1])

    norm_neck = math.hypot(*v_neck)
    norm_torso = math.hypot(*v_torso)
    if norm_neck < 1e-6 or norm_torso < 1e-6:
        return 0.0

    cos_theta = (v_neck[0] * v_torso[0] + v_neck[1] * v_torso[1]) / (
        norm_neck * norm_torso
    )
    cos_theta = max(-1.0, min(1.0, cos_theta))
    interior_angle = math.degrees(math.acos(cos_theta))
    return max(0.0, 180.0 - interior_angle)


class PostureMonitor:
    """Monitors neck/shoulder slouch angle and alerts on sustained poor posture."""

    MODULE_NAME = "posture"

    def __init__(
        self,
        slouch_angle_threshold: float = 25.0,
        duration_seconds: float = 3.0,
        cooldown_seconds: float = 5.0,
        min_visibility: float = 0.3,
        model_path: str | Path | None = None,
    ) -> None:
        """Initialize the MediaPipe PoseLandmarker posture monitor.

        Args:
            slouch_angle_threshold: Slouch angle (degrees from upright) above which
                posture is considered poor. Defaults to 25.0 degrees.
            duration_seconds: Seconds poor posture must persist before alerting.
            cooldown_seconds: Minimum seconds between repeated ``"poor_posture"`` events.
            min_visibility: Minimum landmark visibility required for computation.
            model_path: Optional path to ``pose_landmarker_lite.task``.
        """
        self.slouch_angle_threshold = float(slouch_angle_threshold)
        self.duration_seconds = max(0.0, float(duration_seconds))
        self.min_visibility = float(min_visibility)
        self.event_limiter = EventCooldown(default_cooldown=cooldown_seconds)
        self.landmarker = create_pose_landmarker(model_path=model_path, num_poses=1)
        self._last_timestamp_ms = 0
        self._bad_posture_start: float | None = None
        self.last_angle: float | None = None

    def _select_side_keypoints(
        self, landmarks: list[Any], width: int, height: int
    ) -> tuple[
        tuple[int, int],
        tuple[int, int],
        tuple[int, int],
        float,
    ] | None:
        """Pick the better-visible side (left or right) for ear, shoulder, and hip."""
        sides = (
            (
                landmarks[PoseLandmark.LEFT_EAR],
                landmarks[PoseLandmark.LEFT_SHOULDER],
                landmarks[PoseLandmark.LEFT_HIP],
            ),
            (
                landmarks[PoseLandmark.RIGHT_EAR],
                landmarks[PoseLandmark.RIGHT_SHOULDER],
                landmarks[PoseLandmark.RIGHT_HIP],
            ),
        )

        best_side = None
        best_min_vis = -1.0
        for ear, shoulder, hip in sides:
            min_vis = min(
                landmark_visibility(ear),
                landmark_visibility(shoulder),
                landmark_visibility(hip),
            )
            if min_vis > best_min_vis:
                best_min_vis = min_vis
                best_side = (ear, shoulder, hip)

        if best_side is None or best_min_vis < self.min_visibility:
            return None

        ear, shoulder, hip = best_side
        ear_px = (int(ear.x * width), int(ear.y * height))
        shoulder_px = (int(shoulder.x * width), int(shoulder.y * height))
        hip_px = (int(hip.x * width), int(hip.y * height))
        return ear_px, shoulder_px, hip_px, best_min_vis

    def process(self, frame: Any) -> tuple[Any, list[dict[str, Any]]]:
        """Analyze pose keypoints, draw posture overlay, and emit poor-posture alerts."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return frame, []

        annotated_frame = frame.copy()
        height, width = annotated_frame.shape[:2]

        self._last_timestamp_ms = next_timestamp_ms(self._last_timestamp_ms)
        mp_image = bgr_to_mp_image(frame)
        result = self.landmarker.detect_for_video(mp_image, self._last_timestamp_ms)

        events: list[dict[str, Any]] = []
        bottom_tag = "Posture: --"
        bottom_color = (180, 180, 180)
        alert_active = False
        slouch_angle = 0.0

        landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
        keypoints = (
            self._select_side_keypoints(landmarks, width, height)
            if landmarks is not None
            else None
        )

        if keypoints is None:
            self._bad_posture_start = None
            self.last_angle = None
        else:
            ear_px, shoulder_px, hip_px, confidence = keypoints
            slouch_angle = _compute_slouch_angle(ear_px, shoulder_px, hip_px)
            self.last_angle = slouch_angle
            now = time.monotonic()

            if slouch_angle >= self.slouch_angle_threshold:
                if self._bad_posture_start is None:
                    self._bad_posture_start = now
                bad_duration = now - self._bad_posture_start

                if bad_duration >= self.duration_seconds:
                    marker_color = (0, 0, 255)
                    bottom_color = (0, 120, 255)
                    bottom_tag = f"Slouch: {slouch_angle:.0f} deg"
                    alert_active = True
                    event = self.event_limiter.emit(
                        module=self.MODULE_NAME,
                        event="poor_posture",
                        confidence=confidence,
                    )
                    if event is not None:
                        events.append(event)
                else:
                    marker_color = (0, 165, 255)
                    bottom_color = (0, 200, 255)
                    bottom_tag = f"Slouch: {slouch_angle:.0f} deg"
            else:
                self._bad_posture_start = None
                marker_color = (0, 200, 0)
                bottom_color = (180, 255, 180)
                bottom_tag = f"Slouch: {slouch_angle:.0f} deg"

            # Lightweight posture landmarks and angle readout
            cv2.line(annotated_frame, ear_px, shoulder_px, marker_color, 2, cv2.LINE_AA)
            cv2.line(annotated_frame, shoulder_px, hip_px, marker_color, 2, cv2.LINE_AA)
            for pt in (ear_px, shoulder_px, hip_px):
                cv2.circle(annotated_frame, pt, 5, marker_color, -1)
                cv2.circle(annotated_frame, pt, 6, (255, 255, 255), 1)

            cv2.putText(
                annotated_frame,
                f"{slouch_angle:.0f} deg",
                (shoulder_px[0] + 10, shoulder_px[1] + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                marker_color,
                1,
                cv2.LINE_AA,
            )

        add_bottom_status_tag(annotated_frame, self.MODULE_NAME, bottom_tag, bottom_color)
        if alert_active:
            draw_active_alert_badge(
                annotated_frame, f"ALERT: POOR POSTURE ({slouch_angle:.0f} deg)"
            )

        return annotated_frame, events

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
