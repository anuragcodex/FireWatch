"""Stage 3: the alert an operator receives.

The message is built from facts by a fixed template, so it never invents numbers. (An LLM can rephrase it,
but the template version is what we evaluate and what the demo shows by default.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def compass(deg: float) -> str:
    pts = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return pts[int((deg % 360) / 22.5 + 0.5) % 16]


@dataclass
class Alert:
    camera: str
    epoch: int
    confidence: float
    bearing_deg: float | None = None
    vlm_label: str | None = None
    vlm_reason: str | None = None
    wind_speed_kmh: float | None = None
    wind_from_deg: float | None = None
    humidity_pct: float | None = None
    satellite: str | None = None
    extra: dict = field(default_factory=dict)

    def level(self) -> str:
        return "HIGH" if self.confidence >= 0.8 else ("MEDIUM" if self.confidence >= 0.5 else "LOW")

    def text(self) -> str:
        t = datetime.fromtimestamp(self.epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        lines = [f"[{self.level()}] Possible wildfire smoke - camera {self.camera} - {t}",
                 f"Confidence: {self.confidence:.0%}"]
        if self.bearing_deg is not None:
            lines.append(f"Direction from camera: {self.bearing_deg:.0f} deg ({compass(self.bearing_deg)})")
        if self.vlm_label:
            lines.append(f"Second opinion: {self.vlm_label}" + (f" - {self.vlm_reason}" if self.vlm_reason else ""))
        if self.wind_speed_kmh is not None and self.wind_from_deg is not None:
            to = (self.wind_from_deg + 180) % 360
            lines.append(f"Wind: {self.wind_speed_kmh:.0f} km/h from {compass(self.wind_from_deg)} "
                         f"(smoke/fire pushed toward {compass(to)})")
        if self.humidity_pct is not None:
            note = " - fog/low cloud possible" if self.humidity_pct >= 90 else ""
            lines.append(f"Humidity: {self.humidity_pct:.0f}%{note}")
        if self.satellite:
            lines.append(f"Satellite: {self.satellite}")
        lines.append("Action: verify on the live camera feed before dispatch.")
        return "\n".join(lines)
