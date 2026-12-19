"""Standardized event formatting and per-event cooldown management."""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any


def format_event(
    module: str,
    event: str,
    confidence: float,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Create a standard Paritrana event dictionary.

    Args:
        module: Name of the emitting vision module (e.g., "crowd").
        event: Event identifier (e.g., "overcrowding").
        confidence: Detection confidence score in [0.0, 1.0].
        timestamp: Optional ISO-8601 timestamp string; defaults to current local time.

    Returns:
        Dictionary matching ``{"module": str, "event": str, "confidence": float, "timestamp": str}``.
    """
    return {
        "module": str(module),
        "event": str(event),
        "confidence": round(float(confidence), 4),
        "timestamp": timestamp or datetime.now().isoformat(timespec="seconds"),
    }


class EventCooldown:
    """Enforces a configurable per-event cooldown timer to prevent alert spam."""

    def __init__(self, default_cooldown: float = 5.0) -> None:
        """Initialize the cooldown tracker.

        Args:
            default_cooldown: Minimum seconds between consecutive emissions of the
                same ``(module, event)`` pair. Defaults to 5.0 seconds.
        """
        self.default_cooldown = max(0.0, float(default_cooldown))
        self._last_emitted: dict[tuple[str, str], float] = {}

    def can_emit(
        self,
        module: str,
        event: str,
        cooldown: float | None = None,
    ) -> bool:
        """Return True if the event is outside its cooldown window."""
        window = self.default_cooldown if cooldown is None else max(0.0, float(cooldown))
        if window <= 0.0:
            return True

        key = (module, event)
        last_time = self._last_emitted.get(key)
        if last_time is None:
            return True

        return (time.monotonic() - last_time) >= window

    def emit(
        self,
        module: str,
        event: str,
        confidence: float,
        cooldown: float | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any] | None:
        """Format and emit an event if its cooldown has elapsed, otherwise return None."""
        if not self.can_emit(module=module, event=event, cooldown=cooldown):
            return None

        self._last_emitted[(module, event)] = time.monotonic()
        return format_event(
            module=module,
            event=event,
            confidence=confidence,
            timestamp=timestamp,
        )

    def reset(self, module: str | None = None, event: str | None = None) -> None:
        """Clear cooldown state for a specific event, module, or all events."""
        if module is None and event is None:
            self._last_emitted.clear()
            return

        keys_to_remove = [
            key
            for key in self._last_emitted
            if (module is None or key[0] == module)
            and (event is None or key[1] == event)
        ]
        for key in keys_to_remove:
            del self._last_emitted[key]
