"""Accessibility gesture-to-phrase communicator using MediaPipe FaceLandmarker."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Any

import cv2

from utils.events import EventCooldown
from utils.face_metrics import (
    compute_average_ear,
    compute_mouth_aspect_ratio,
    draw_face_contours,
)
from utils.models import (
    bgr_to_mp_image,
    create_face_landmarker,
    next_timestamp_ms,
)
from utils.overlay import add_bottom_status_tag, draw_active_alert_badge


class AccessibilityCommunicator:
    """Maps intentional eye/mouth gestures to assistive communication phrases."""

    MODULE_NAME = "accessibility"

    def __init__(
        self,
        ear_threshold: float = 0.21,
        mar_threshold: float = 0.55,
        double_blink_window: float = 1.2,
        short_blink_min_seconds: float = 0.08,
        short_blink_max_seconds: float = 0.7,
        long_blink_min_seconds: float = 1.0,
        long_blink_max_seconds: float = 2.0,
        mouth_open_seconds: float = 1.0,
        phrase_display_seconds: float = 3.0,
        cooldown_seconds: float = 5.0,
        model_path: str | Path | None = None,
    ) -> None:
        """Initialize the MediaPipe FaceLandmarker accessibility communicator."""
        self.ear_threshold = float(ear_threshold)
        self.mar_threshold = float(mar_threshold)
        self.double_blink_window = float(double_blink_window)
        self.short_blink_min_seconds = float(short_blink_min_seconds)
        self.short_blink_max_seconds = float(short_blink_max_seconds)
        self.long_blink_min_seconds = float(long_blink_min_seconds)
        self.long_blink_max_seconds = float(long_blink_max_seconds)
        self.mouth_open_seconds = max(0.0, float(mouth_open_seconds))
        self.phrase_display_seconds = max(0.5, float(phrase_display_seconds))

        self.event_limiter = EventCooldown(default_cooldown=cooldown_seconds)
        self.landmarker = create_face_landmarker(model_path=model_path, num_faces=1)
        self._last_timestamp_ms = 0

        self._eyes_closed_start: float | None = None
        self._blink_timestamps: deque[float] = deque()
        self._mouth_open_start: float | None = None
        self._active_phrase: str | None = None
        self._active_phrase_until: float = 0.0

    def _trigger_phrase(
        self,
        phrase: str,
        confidence: float,
        now: float,
        events: list[dict[str, Any]],
    ) -> None:
        self._active_phrase = phrase
        self._active_phrase_until = now + self.phrase_display_seconds
        event = self.event_limiter.emit(
            module=self.MODULE_NAME,
            event=f"phrase:{phrase}",
            confidence=confidence,
        )
        if event is not None:
            events.append(event)

    def process(self, frame: Any) -> tuple[Any, list[dict[str, Any]]]:
        """Detect intentional facial gestures, render active phrase, and emit events."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return frame, []

        annotated_frame = frame.copy()
        height, width = annotated_frame.shape[:2]

        self._last_timestamp_ms = next_timestamp_ms(self._last_timestamp_ms)
        mp_image = bgr_to_mp_image(frame)
        result = self.landmarker.detect_for_video(mp_image, self._last_timestamp_ms)

        events: list[dict[str, Any]] = []
        now = time.monotonic()
        bottom_tag = "Acc: --"
        bottom_color = (180, 180, 180)

        landmarks = result.face_landmarks[0] if result.face_landmarks else None
        if landmarks is None:
            self._eyes_closed_start = None
            self._mouth_open_start = None
        else:
            ear = compute_average_ear(landmarks, width, height)
            mar = compute_mouth_aspect_ratio(landmarks, width, height)

            eyes_closed = ear < self.ear_threshold
            mouth_open = mar >= self.mar_threshold

            # Eye gestures: double blink ("Need Water") and long blink ("Need Help")
            if eyes_closed:
                if self._eyes_closed_start is None:
                    self._eyes_closed_start = now
            elif self._eyes_closed_start is not None:
                closed_duration = now - self._eyes_closed_start
                self._eyes_closed_start = None

                if (
                    self.long_blink_min_seconds
                    <= closed_duration
                    <= self.long_blink_max_seconds
                ):
                    self._blink_timestamps.clear()
                    self._trigger_phrase("Need Help", 0.9, now, events)
                elif (
                    self.short_blink_min_seconds
                    <= closed_duration
                    < self.short_blink_max_seconds
                ):
                    self._blink_timestamps.append(now)
                    cutoff = now - self.double_blink_window
                    while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
                        self._blink_timestamps.popleft()
                    if len(self._blink_timestamps) >= 2:
                        self._blink_timestamps.clear()
                        self._trigger_phrase("Need Water", 0.9, now, events)

            # Mouth gesture: wide open >= 1.0s ("In Pain")
            if mouth_open:
                if self._mouth_open_start is None:
                    self._mouth_open_start = now
                if (now - self._mouth_open_start) >= self.mouth_open_seconds:
                    conf = min(
                        1.0, max(0.6, (mar / max(self.mar_threshold, 1e-6)) * 0.8)
                    )
                    self._trigger_phrase("In Pain", conf, now, events)
            else:
                self._mouth_open_start = None

            bottom_color = (180, 255, 180)
            bottom_tag = f"Acc: EAR {ear:.2f} MAR {mar:.2f}"
            if eyes_closed and self._eyes_closed_start is not None:
                bottom_color = (0, 200, 255)
                bottom_tag = f"Acc: Hold {now - self._eyes_closed_start:.1f}s"
            elif mouth_open and self._mouth_open_start is not None:
                bottom_color = (0, 200, 255)
                bottom_tag = f"Acc: Mouth {now - self._mouth_open_start:.1f}s"

            draw_face_contours(
                annotated_frame,
                landmarks,
                width,
                height,
                eye_color=(0, 165, 255) if eyes_closed else (0, 220, 0),
                mouth_color=(0, 165, 255) if mouth_open else (255, 200, 0),
            )

        add_bottom_status_tag(annotated_frame, self.MODULE_NAME, bottom_tag, bottom_color)

        if self._active_phrase is not None and now <= self._active_phrase_until:
            draw_active_alert_badge(
                annotated_frame,
                f"ASSISTANCE: {self._active_phrase}",
                bg_color=(180, 70, 0),
            )
        elif now > self._active_phrase_until:
            self._active_phrase = None

        return annotated_frame, events

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
