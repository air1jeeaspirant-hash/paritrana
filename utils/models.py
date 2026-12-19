"""Model download and MediaPipe Tasks API initialization helpers."""

from __future__ import annotations

from pathlib import Path
import shutil
import time
from typing import Any
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
POSE_MODEL_PATH = MODELS_DIR / "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def _ensure_model_file(target: Path, url: str, label: str) -> Path:
    """Download a MediaPipe `.task` model file atomically if missing or empty."""
    if target.exists() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".task.tmp")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with tmp_path.open("wb") as out_file:
                shutil.copyfileobj(response, out_file)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded {label} model file is empty.")
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target


def ensure_pose_landmarker_model(model_path: str | Path | None = None) -> Path:
    """Ensure `models/pose_landmarker_lite.task` exists locally, downloading if missing."""
    target = Path(model_path) if model_path is not None else POSE_MODEL_PATH
    return _ensure_model_file(target, POSE_MODEL_URL, "PoseLandmarker")


def ensure_face_landmarker_model(model_path: str | Path | None = None) -> Path:
    """Ensure `models/face_landmarker.task` exists locally, downloading if missing."""
    target = Path(model_path) if model_path is not None else FACE_MODEL_PATH
    return _ensure_model_file(target, FACE_MODEL_URL, "FaceLandmarker")


def create_pose_landmarker(
    model_path: str | Path | None = None,
    num_poses: int = 1,
    min_pose_detection_confidence: float = 0.5,
    min_pose_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> vision.PoseLandmarker:
    """Create a MediaPipe `PoseLandmarker` configured for `RunningMode.VIDEO`."""
    resolved_path = ensure_pose_landmarker_model(model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(resolved_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=min_pose_detection_confidence,
        min_pose_presence_confidence=min_pose_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return vision.PoseLandmarker.create_from_options(options)


def create_face_landmarker(
    model_path: str | Path | None = None,
    num_faces: int = 1,
    min_face_detection_confidence: float = 0.5,
    min_face_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> vision.FaceLandmarker:
    """Create a MediaPipe `FaceLandmarker` configured for `RunningMode.VIDEO`."""
    resolved_path = ensure_face_landmarker_model(model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(resolved_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=num_faces,
        min_face_detection_confidence=min_face_detection_confidence,
        min_face_presence_confidence=min_face_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return vision.FaceLandmarker.create_from_options(options)


def bgr_to_mp_image(frame) -> mp.Image:
    """Convert an OpenCV BGR numpy array into a MediaPipe `SRGB` Image."""
    import cv2

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)


def next_timestamp_ms(last_timestamp_ms: int) -> int:
    """Return a strictly increasing millisecond timestamp for VIDEO mode."""
    ts = int(time.monotonic() * 1000)
    if ts <= last_timestamp_ms:
        ts = last_timestamp_ms + 1
    return ts


def landmark_visibility(landmark: Any) -> float:
    """Return a landmark's visibility score, defaulting to 1.0 when omitted."""
    vis = getattr(landmark, "visibility", None)
    return float(vis) if vis is not None else 1.0

