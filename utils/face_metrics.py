"""Shared facial geometry metrics and contour drawing helpers for FaceLandmarker."""

from __future__ import annotations

import math
from typing import Any

import cv2
from mediapipe.tasks.python.vision import FaceLandmarksConnections

LEFT_EYE_EAR_INDICES = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_EAR_INDICES = (33, 160, 158, 133, 153, 144)

NOSE_TIP_INDEX = 1
FOREHEAD_INDEX = 10
CHIN_INDEX = 152
RIGHT_EYE_OUTER_INDEX = 33
LEFT_EYE_OUTER_INDEX = 263


def _to_px(landmark: Any, width: int, height: int) -> tuple[float, float]:
    return (landmark.x * width, landmark.y * height)


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def compute_eye_aspect_ratio(
    landmarks: list[Any],
    indices: tuple[int, int, int, int, int, int],
    width: int,
    height: int,
) -> float:
    """Compute 6-point Eye Aspect Ratio (EAR) in pixel coordinates."""
    p1, p2, p3, p4, p5, p6 = (_to_px(landmarks[i], width, height) for i in indices)
    horiz = _dist(p1, p4)
    if horiz < 1e-6:
        return 0.0
    vert = _dist(p2, p6) + _dist(p3, p5)
    return vert / (2.0 * horiz)


def compute_average_ear(landmarks: list[Any], width: int, height: int) -> float:
    """Compute average EAR across left and right eyes."""
    left_ear = compute_eye_aspect_ratio(landmarks, LEFT_EYE_EAR_INDICES, width, height)
    right_ear = compute_eye_aspect_ratio(
        landmarks, RIGHT_EYE_EAR_INDICES, width, height
    )
    return (left_ear + right_ear) * 0.5


def compute_mouth_aspect_ratio(
    landmarks: list[Any], width: int, height: int
) -> float:
    """Compute inner-lip Mouth Aspect Ratio (MAR) in pixel coordinates."""
    left_corner = _to_px(landmarks[78], width, height)
    right_corner = _to_px(landmarks[308], width, height)
    horiz = _dist(left_corner, right_corner)
    if horiz < 1e-6:
        return 0.0

    v_left = _dist(
        _to_px(landmarks[82], width, height), _to_px(landmarks[87], width, height)
    )
    v_mid = _dist(
        _to_px(landmarks[13], width, height), _to_px(landmarks[14], width, height)
    )
    v_right = _dist(
        _to_px(landmarks[312], width, height), _to_px(landmarks[317], width, height)
    )
    return (v_left + v_mid + v_right) / (3.0 * horiz)


def compute_head_pose_ratios(landmarks: list[Any]) -> tuple[float, float]:
    """Return normalized ``(yaw_ratio, pitch_ratio)`` from key facial landmarks."""
    nose = landmarks[NOSE_TIP_INDEX]
    left_outer = landmarks[LEFT_EYE_OUTER_INDEX]
    right_outer = landmarks[RIGHT_EYE_OUTER_INDEX]
    forehead = landmarks[FOREHEAD_INDEX]
    chin = landmarks[CHIN_INDEX]

    eye_center_x = (left_outer.x + right_outer.x) * 0.5
    eye_span = max(abs(left_outer.x - right_outer.x), 1e-6)
    yaw_ratio = (nose.x - eye_center_x) / eye_span

    face_center_y = (forehead.y + chin.y) * 0.5
    face_height = max(abs(chin.y - forehead.y), 1e-6)
    pitch_ratio = (nose.y - face_center_y) / face_height

    return yaw_ratio, pitch_ratio


def draw_face_contours(
    frame: Any,
    landmarks: list[Any],
    width: int,
    height: int,
    eye_color: tuple[int, int, int] = (0, 220, 0),
    mouth_color: tuple[int, int, int] = (255, 200, 0),
) -> None:
    """Draw left eye, right eye, and mouth contours on ``frame``."""
    groups = (
        (FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE, eye_color),
        (FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE, eye_color),
        (FaceLandmarksConnections.FACE_LANDMARKS_LIPS, mouth_color),
    )
    for connections, color in groups:
        for conn in connections:
            p1 = landmarks[conn.start]
            p2 = landmarks[conn.end]
            pt1 = (int(p1.x * width), int(p1.y * height))
            pt2 = (int(p2.x * width), int(p2.y * height))
            cv2.line(frame, pt1, pt2, color, 1, cv2.LINE_AA)
