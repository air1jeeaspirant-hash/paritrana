"""Compact, non-intrusive OpenCV overlay helpers for Paritrana modules."""

from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

_BAR_HEIGHT = 26
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SCALE = 0.45

# Per-thread state so sequential modules in one frame share one bottom status bar
# and stack active top-left alert badges without overlapping.
_THREAD_STATE: dict[int, dict[str, Any]] = {}


def _get_state() -> dict[str, Any]:
    tid = threading.get_ident()
    state = _THREAD_STATE.get(tid)
    if state is None:
        state = {"tags": {}, "clean_strip": None, "alerts": 0, "shape": None}
        _THREAD_STATE[tid] = state
    return state


def add_bottom_status_tag(
    frame: Any,
    module_key: str,
    tag: str,
    color: tuple[int, int, int] = (230, 230, 230),
) -> None:
    """Render a single compact semi-transparent status bar at the bottom edge."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return

    height, width = frame.shape[:2]
    if height < _BAR_HEIGHT + 4:
        return

    state = _get_state()
    if module_key in state["tags"] or state["shape"] != (height, width):
        state["tags"] = {}
        state["clean_strip"] = frame[height - _BAR_HEIGHT : height, :].copy()
        state["alerts"] = 0
        state["shape"] = (height, width)
    elif state["clean_strip"] is not None:
        frame[height - _BAR_HEIGHT : height, :] = state["clean_strip"]

    state["tags"][module_key] = (tag, color)

    roi = frame[height - _BAR_HEIGHT : height, :]
    dark = np.zeros_like(roi)
    cv2.addWeighted(roi, 0.45, dark, 0.55, 0.0, dst=roi)

    x_cursor = 10
    baseline_y = height - 8
    items = list(state["tags"].values())
    for idx, (text, text_color) in enumerate(items):
        if idx > 0:
            sep = " | "
            (sep_w, _), _ = cv2.getTextSize(sep, _FONT, _FONT_SCALE, 1)
            if x_cursor + sep_w >= width - 8:
                break
            cv2.putText(
                frame,
                sep,
                (x_cursor, baseline_y),
                _FONT,
                _FONT_SCALE,
                (170, 170, 170),
                1,
                cv2.LINE_AA,
            )
            x_cursor += sep_w

        (text_w, _), _ = cv2.getTextSize(text, _FONT, _FONT_SCALE, 1)
        if x_cursor + text_w >= width - 6:
            break
        cv2.putText(
            frame,
            text,
            (x_cursor, baseline_y),
            _FONT,
            _FONT_SCALE,
            text_color,
            1,
            cv2.LINE_AA,
        )
        x_cursor += text_w


def draw_active_alert_badge(
    frame: Any,
    text: str,
    bg_color: tuple[int, int, int] = (0, 0, 210),
) -> None:
    """Draw a compact top-left alert badge only when an alert is actively firing."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return

    height, width = frame.shape[:2]
    state = _get_state()
    alert_idx = state["alerts"]
    state["alerts"] = alert_idx + 1

    y1 = 10 + alert_idx * 34
    y2 = y1 + 28
    if y2 >= height - _BAR_HEIGHT:
        return

    (text_w, _), _ = cv2.getTextSize(text, _FONT, 0.55, 2)
    x2 = min(width - 10, 26 + text_w)
    cv2.rectangle(frame, (10, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        frame,
        text,
        (18, y1 + 20),
        _FONT,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
