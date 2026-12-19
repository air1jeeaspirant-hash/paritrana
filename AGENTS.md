# Paritrana Project Rules

These architectural and engineering rules apply to all tasks in the **Paritrana** workspace.

## 1. Vision Module Contract
- Every vision module in `modules/` must expose:
  ```python
  annotated_frame, events = module.process(frame)
  ```
- `annotated_frame` must be a valid OpenCV image (`numpy.ndarray` in BGR format) ready for display.
- `events` must be a `list[dict]` (empty list `[]` when no alerts are triggered).

## 2. Standard Event Schema
- Every emitted event must be a `dict` with this exact structure:
  ```python
  {"module": str, "event": str, "confidence": float, "timestamp": str}
  ```
- Use `utils/events.py` to format events and enforce per-event cooldowns.

## 3. MediaPipe API Standard
- Always use the current MediaPipe Tasks API (`PoseLandmarker` and `FaceLandmarker` from `mediapipe.tasks.python.vision`).
- Never use the deprecated `mp.solutions` API.

## 4. Non-Blocking Audio Alerts
- Never block the OpenCV frame loop with audio calls.
- Always run `pyttsx3` speech synthesis in a background thread.
- Always wrap `winsound` usage in a cross-platform `try/except ImportError` (or platform guard) so the codebase runs on non-Windows systems as well.

## 5. Local-First & Lightweight
- Keep all inference, alerts, and dashboard functionality strictly local and lightweight.
- Do not introduce cloud APIs or custom model training pipelines.
