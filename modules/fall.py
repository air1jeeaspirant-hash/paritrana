"""Fall detection vision module using MediaPipe PoseLandmarker."""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import time
from typing import Any

import cv2
from mediapipe.tasks.python.vision import PoseLandmark, PoseLandmarksConnections

from utils.events import EventCooldown
from utils.models import (
    bgr_to_mp_image,
    create_pose_landmarker,
    landmark_visibility,
    next_timestamp_ms,
)
from utils.overlay import add_bottom_status_tag, draw_active_alert_badge


class FallDetector:
    """Detects sudden falls followed by horizontal torso and post-drop stillness."""

    MODULE_NAME = "fall"

    def __init__(
        self,
        drop_threshold: float = 0.15,
        drop_window_seconds: float = 1.5,
        horizontal_angle_threshold: float = 35.0,
        stillness_threshold: float = 0.025,
        stillness_seconds: float = 2.0,
        cooldown_seconds: float = 5.0,
        min_visibility: float = 0.3,
        model_path: str | Path | None = None,
    ) -> None:
        """Initialize the MediaPipe PoseLandmarker fall detector.

        Args:
            drop_threshold: Minimum normalized vertical hip drop within
                ``drop_window_seconds`` to count as a sudden drop.
            drop_window_seconds: Lookback window (seconds) for measuring hip drop.
            horizontal_angle_threshold: Maximum torso angle from horizontal (degrees)
                considered lying/horizontal.
            stillness_threshold: Maximum normalized torso center movement between
                frames considered still.
            stillness_seconds: Required post-drop horizontal stillness duration before
                emitting ``"fall_detected"``.
            cooldown_seconds: Minimum seconds between repeated ``"fall_detected"`` events.
            min_visibility: Minimum landmark visibility required for tracking.
            model_path: Optional path to ``pose_landmarker_lite.task``.
        """
        self.drop_threshold = float(drop_threshold)
        self.drop_window_seconds = float(drop_window_seconds)
        self.horizontal_angle_threshold = float(horizontal_angle_threshold)
        self.stillness_threshold = float(stillness_threshold)
        self.stillness_seconds = max(0.0, float(stillness_seconds))
        self.min_visibility = float(min_visibility)
        self.event_limiter = EventCooldown(default_cooldown=cooldown_seconds)

        self.landmarker = create_pose_landmarker(model_path=model_path, num_poses=1)
        self._last_timestamp_ms = 0
        self._hip_history: deque[tuple[float, float]] = deque()
        self._drop_detected_at: float | None = None
        self._stillness_start: float | None = None
        self._prev_center: tuple[float, float] | None = None

    def _average_visible(
        self, landmarks: list[Any], indices: tuple[int, ...]
    ) -> tuple[float, float, float] | None:
        """Average normalized (x, y, visibility) across visible landmarks in ``indices``."""
        visible = [
            landmarks[idx]
            for idx in indices
            if landmark_visibility(landmarks[idx]) >= self.min_visibility
        ]
        if not visible:
            return None

        avg_x = sum(lm.x for lm in visible) / len(visible)
        avg_y = sum(lm.y for lm in visible) / len(visible)
        avg_vis = sum(landmark_visibility(lm) for lm in visible) / len(visible)
        return avg_x, avg_y, avg_vis

    def _draw_skeleton_and_box(
        self,
        frame: Any,
        landmarks: list[Any],
        width: int,
        height: int,
        color: tuple[int, int, int],
    ) -> None:
        """Draw pose skeleton connections and a bounding box around visible landmarks."""
        visible_pts: dict[int, tuple[int, int]] = {}
        for idx, lm in enumerate(landmarks):
            if landmark_visibility(lm) >= self.min_visibility:
                px = max(0, min(width - 1, int(lm.x * width)))
                py = max(0, min(height - 1, int(lm.y * height)))
                visible_pts[idx] = (px, py)

        for conn in PoseLandmarksConnections.POSE_LANDMARKS:
            if conn.start in visible_pts and conn.end in visible_pts:
                cv2.line(
                    frame,
                    visible_pts[conn.start],
                    visible_pts[conn.end],
                    color,
                    2,
                    cv2.LINE_AA,
                )

        for pt in visible_pts.values():
            cv2.circle(frame, pt, 3, color, -1)

        if visible_pts:
            xs = [pt[0] for pt in visible_pts.values()]
            ys = [pt[1] for pt in visible_pts.values()]
            pad = 12
            x1 = max(0, min(xs) - pad)
            y1 = max(0, min(ys) - pad)
            x2 = min(width - 1, max(xs) + pad)
            y2 = min(height - 1, max(ys) + pad)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    def process(self, frame: Any) -> tuple[Any, list[dict[str, Any]]]:
        """Analyze pose trajectory for sudden falls and emit fall alerts."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return frame, []

        annotated_frame = frame.copy()
        height, width = annotated_frame.shape[:2]

        self._last_timestamp_ms = next_timestamp_ms(self._last_timestamp_ms)
        mp_image = bgr_to_mp_image(frame)
        result = self.landmarker.detect_for_video(mp_image, self._last_timestamp_ms)

        events: list[dict[str, Any]] = []
        bottom_tag = "Fall: --"
        bottom_color = (180, 180, 180)
        marker_color = (180, 180, 180)
        alert_active = False

        landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
        if landmarks is not None:
            mid_shoulder = self._average_visible(
                landmarks,
                (PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER),
            )
            mid_hip = self._average_visible(
                landmarks,
                (PoseLandmark.LEFT_HIP, PoseLandmark.RIGHT_HIP),
            )

            if mid_shoulder is not None and mid_hip is not None:
                now = time.monotonic()
                sh_x, sh_y, sh_vis = mid_shoulder
                hip_x, hip_y, hip_vis = mid_hip
                confidence = min(sh_vis, hip_vis)

                # Update rolling hip height history and detect sudden drop
                self._hip_history.append((now, hip_y))
                cutoff = now - self.drop_window_seconds
                while self._hip_history and self._hip_history[0][0] < cutoff:
                    self._hip_history.popleft()

                min_recent_hip_y = min(y for _, y in self._hip_history)
                if (hip_y - min_recent_hip_y) >= self.drop_threshold:
                    self._drop_detected_at = now

                # Compute torso angle from horizontal in pixel space
                dx_px = abs(sh_x - hip_x) * width
                dy_px = abs(sh_y - hip_y) * height
                torso_angle = math.degrees(math.atan2(dy_px, dx_px))
                is_horizontal = torso_angle <= self.horizontal_angle_threshold

                # Measure frame-to-frame torso center movement
                center = ((sh_x + hip_x) * 0.5, (sh_y + hip_y) * 0.5)
                if self._prev_center is None:
                    is_still = False
                else:
                    movement = math.hypot(
                        center[0] - self._prev_center[0],
                        center[1] - self._prev_center[1],
                    )
                    is_still = movement <= self.stillness_threshold
                self._prev_center = center

                if (
                    not is_horizontal
                    and torso_angle > self.horizontal_angle_threshold + 15.0
                ):
                    self._drop_detected_at = None
                    self._stillness_start = None

                if self._drop_detected_at is not None and is_horizontal:
                    if is_still:
                        if self._stillness_start is None:
                            self._stillness_start = now
                        still_duration = now - self._stillness_start
                        if still_duration >= self.stillness_seconds:
                            marker_color = (0, 0, 255)
                            bottom_color = (0, 120, 255)
                            bottom_tag = f"Fall: ALERT ({torso_angle:.0f} deg)"
                            alert_active = True
                            event = self.event_limiter.emit(
                                module=self.MODULE_NAME,
                                event="fall_detected",
                                confidence=confidence,
                            )
                            if event is not None:
                                events.append(event)
                        else:
                            marker_color = (0, 165, 255)
                            bottom_color = (0, 200, 255)
                            bottom_tag = f"Fall: Check {still_duration:.1f}s"
                    else:
                        self._stillness_start = None
                        marker_color = (0, 165, 255)
                        bottom_color = (0, 200, 255)
                        bottom_tag = f"Fall: Drop ({torso_angle:.0f} deg)"
                else:
                    self._stillness_start = None
                    marker_color = (0, 200, 0)
                    bottom_color = (180, 255, 180)
                    bottom_tag = f"Torso: {torso_angle:.0f} deg"

                self._draw_skeleton_and_box(
                    annotated_frame, landmarks, width, height, marker_color
                )
            else:
                self._prev_center = None
                self._stillness_start = None
                self._draw_skeleton_and_box(
                    annotated_frame, landmarks, width, height, marker_color
                )
        else:
            self._prev_center = None
            self._stillness_start = None

        add_bottom_status_tag(annotated_frame, self.MODULE_NAME, bottom_tag, bottom_color)
        if alert_active:
            draw_active_alert_badge(annotated_frame, "ALERT: FALL DETECTED")

        return annotated_frame, events

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
