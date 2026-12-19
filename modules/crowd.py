"""Crowd monitoring vision module using YOLOv8n."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from utils.events import EventCooldown
from utils.overlay import add_bottom_status_tag, draw_active_alert_badge

_DEFAULT_LOCAL_MODEL = Path(__file__).resolve().parent.parent / "models" / "yolov8n.pt"


class CrowdMonitor:
    """Detects people in a video frame and alerts on overcrowding."""

    MODULE_NAME = "crowd"
    PERSON_CLASS_ID = 0

    def __init__(
        self,
        threshold: int = 5,
        conf_threshold: float = 0.35,
        cooldown_seconds: float = 5.0,
        model_path: str | Path | None = None,
    ) -> None:
        """Initialize the YOLOv8n crowd monitor.

        Args:
            threshold: Maximum allowed people before triggering an overcrowding event.
            conf_threshold: Minimum YOLO detection confidence for a person box.
            cooldown_seconds: Minimum seconds between repeated overcrowding events.
            model_path: Optional path to YOLOv8n weights. Defaults to
                ``models/yolov8n.pt`` if present locally, otherwise ``"yolov8n.pt"``.
        """
        self.threshold = int(threshold)
        self.conf_threshold = float(conf_threshold)
        self.event_limiter = EventCooldown(default_cooldown=cooldown_seconds)
        self.last_count = 0

        if model_path is not None:
            resolved_model = str(model_path)
        elif _DEFAULT_LOCAL_MODEL.exists():
            resolved_model = str(_DEFAULT_LOCAL_MODEL)
        else:
            resolved_model = "yolov8n.pt"

        self.model = YOLO(resolved_model)

    def process(self, frame: Any) -> tuple[Any, list[dict[str, Any]]]:
        """Run person detection, annotate the frame, and emit overcrowding alerts.

        Args:
            frame: OpenCV BGR image frame.

        Returns:
            ``(annotated_frame, events)`` where ``events`` is a list of standard event dicts.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return frame, []

        annotated_frame = frame.copy()
        results = self.model.predict(
            frame,
            classes=[self.PERSON_CLASS_ID],
            conf=self.conf_threshold,
            verbose=False,
        )

        detections: list[tuple[int, int, int, int, float]] = []
        boxes = results[0].boxes if results else None
        if boxes is not None and len(boxes) > 0:
            coords_list = boxes.xyxy.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            for coords, conf in zip(coords_list, conf_list):
                x1, y1, x2, y2 = (int(v) for v in coords)
                detections.append((x1, y1, x2, y2, float(conf)))

        person_count = len(detections)
        self.last_count = person_count
        is_overcrowded = person_count > self.threshold

        box_color = (0, 0, 255) if is_overcrowded else (0, 200, 0)
        for x1, y1, x2, y2, conf in detections:
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)
            label = f"Person {conf:.2f}"
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
                cv2.LINE_AA,
            )

        add_bottom_status_tag(
            annotated_frame,
            self.MODULE_NAME,
            f"Crowd: {person_count}/{self.threshold}",
            color=(0, 120, 255) if is_overcrowded else (180, 255, 180),
        )

        events: list[dict[str, Any]] = []
        if is_overcrowded:
            draw_active_alert_badge(
                annotated_frame,
                f"ALERT: OVERCROWDING ({person_count}/{self.threshold})",
            )
            peak_conf = max((conf for *_, conf in detections), default=0.0)
            event = self.event_limiter.emit(
                module=self.MODULE_NAME,
                event="overcrowding",
                confidence=peak_conf,
            )
            if event is not None:
                events.append(event)

        return annotated_frame, events
