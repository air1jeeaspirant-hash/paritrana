"""Non-blocking local audio alert manager using pyttsx3 and winsound."""

from __future__ import annotations

import queue
import threading
from typing import Any

import pyttsx3

try:
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None

_EVENT_VOICE_MESSAGES: dict[str, tuple[str, bool, int, int]] = {
    # event_name: (spoken_instruction, urgent_beep, beep_freq, beep_duration_ms)
    "fall_detected": (
        "Alert! A fall has been detected. Please check on the person immediately.",
        True,
        1400,
        250,
    ),
    "drowsy_eyes": (
        "Warning! Eyes closing detected. Please pull over safely and take a rest.",
        True,
        1200,
        200,
    ),
    "yawning": (
        "Fatigue warning. You are yawning. Stay alert and consider taking a break.",
        False,
        1000,
        150,
    ),
    "distracted_gaze": (
        "Attention! Please keep your eyes on the road.",
        True,
        1200,
        200,
    ),
    "poor_posture": (
        "Posture alert. Please sit up straight and relax your shoulders.",
        False,
        900,
        150,
    ),
    "overcrowding": (
        "Crowd alert. Area limit exceeded. Please disperse or manage crowd flow.",
        True,
        1100,
        200,
    ),
}


class AlertManager:
    """Dispatches TTS and beep alerts on a dedicated background worker thread."""

    def __init__(
        self,
        max_queue_size: int = 10,
        speech_rate: int = 170,
        speech_volume: float = 1.0,
    ) -> None:
        """Initialize the background alert queue and worker thread."""
        self._queue: queue.Queue[tuple[Any, ...] | None] = queue.Queue(
            maxsize=max(2, int(max_queue_size))
        )
        self._speech_rate = int(speech_rate)
        self._speech_volume = max(0.0, min(1.0, float(speech_volume)))
        self._closed = False
        self._lock = threading.Lock()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="paritrana-alert-worker",
            daemon=True,
        )
        self._worker.start()

    def _init_tts_engine(self) -> Any:
        """Initialize pyttsx3 inside the worker thread for COM/SAPI5 safety."""
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._speech_rate)
            engine.setProperty("volume", self._speech_volume)
            return engine
        except Exception:
            return None

    def _play_beep_sync(self, freq: int, duration_ms: int) -> None:
        if winsound is not None:
            try:
                clamped_freq = max(37, min(32767, int(freq)))
                clamped_dur = max(10, int(duration_ms))
                winsound.Beep(clamped_freq, clamped_dur)
                return
            except Exception:
                pass
        try:
            print("\a", end="", flush=True)
        except Exception:
            pass

    def _worker_loop(self) -> None:
        engine = self._init_tts_engine()
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is None:
                        break
                    kind = item[0]
                    if kind == "beep":
                        _, freq, duration_ms = item
                        self._play_beep_sync(freq, duration_ms)
                    elif kind == "speak":
                        _, text = item
                        if engine is None:
                            engine = self._init_tts_engine()
                        if engine is not None and text:
                            try:
                                engine.say(text)
                                engine.runAndWait()
                            except Exception:
                                engine = self._init_tts_engine()
                finally:
                    self._queue.task_done()
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass

    def _clear_pending_locked(self) -> None:
        """Drop all pending queued items (must be called while holding ``self._lock``)."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def _enqueue_items(
        self, items: list[tuple[Any, ...]], drop_pending: bool = False
    ) -> None:
        with self._lock:
            if self._closed:
                return
            if drop_pending or not self._queue.empty():
                self._clear_pending_locked()
            for item in items:
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    break

    def speak(self, text: str, urgent: bool = False) -> None:
        """Queue an offline text-to-speech utterance without blocking."""
        clean_text = str(text).strip()
        if clean_text:
            self._enqueue_items([("speak", clean_text)], drop_pending=urgent)

    def play_beep(self, freq: int = 1000, duration_ms: int = 300) -> None:
        """Queue an audible warning beep without blocking."""
        self._enqueue_items([("beep", int(freq), int(duration_ms))])

    def handle_event(self, event_dict: dict[str, Any], enable_audio: bool = True) -> None:
        """Route a standard Paritrana event dict to actionable TTS and beep alerts."""
        if not enable_audio or not event_dict:
            return

        event_name = str(event_dict.get("event", ""))
        if event_name.startswith("phrase:"):
            phrase = event_name.split(":", 1)[1].strip()
            if phrase:
                self._enqueue_items(
                    [("beep", 1100, 150), ("speak", f"Assistance requested: {phrase}")],
                    drop_pending=True,
                )
            return

        spec = _EVENT_VOICE_MESSAGES.get(event_name)
        if spec is None:
            return

        instruction, is_urgent, beep_freq, beep_dur = spec
        batch: list[tuple[Any, ...]] = []
        if is_urgent:
            batch.append(("beep", beep_freq, beep_dur))
        batch.append(("speak", instruction))
        self._enqueue_items(batch, drop_pending=is_urgent)

    def close(self, timeout: float = 2.0) -> None:
        """Signal the background worker thread to stop and wait briefly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._clear_pending_locked()
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass

        if self._worker.is_alive():
            self._worker.join(timeout=timeout)
