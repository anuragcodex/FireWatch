"""Camera geometry: turn an image column into a compass bearing, and a bearing into a map line.

Camera metadata comes from data/cameras.csv (fill it from the HPWREN camera pages):
    site,lat,lon,heading_deg,hfov_deg,name
heading_deg = compass direction of the image centre (HPWREN names encode it: -n-, -e-, -s-, -w-).
hfov_deg    = horizontal field of view of the camera.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

DIR_HEADING = {"n": 0.0, "ne": 45.0, "e": 90.0, "se": 135.0, "s": 180.0, "sw": 225.0, "w": 270.0, "nw": 315.0}


def load_cameras(path: str | Path = "data/cameras.csv") -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p, comment="#").dropna(subset=["lat", "lon"])
    return df.set_index("site") if len(df) else None


def heading_from_site(site: str) -> float | None:
    """'syp-n' -> 0.0. Rough default when cameras.csv has no heading."""
    parts = site.split("-")
    return DIR_HEADING.get(parts[1]) if len(parts) > 1 else None


def bearing_of_column(x_frac: float, heading_deg: float, hfov_deg: float = 60.0) -> float:
    """x_frac: horizontal position in the image, 0 = left edge, 1 = right edge."""
    return (heading_deg + (x_frac - 0.5) * hfov_deg) % 360.0


def destination(lat: float, lon: float, bearing_deg: float, dist_km: float) -> tuple[float, float]:
    r = 6371.0
    b, d = math.radians(bearing_deg), dist_km / r
    la1, lo1 = math.radians(lat), math.radians(lon)
    la2 = math.asin(math.sin(la1) * math.cos(d) + math.cos(la1) * math.sin(d) * math.cos(b))
    lo2 = lo1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(la1), math.cos(d) - math.sin(la1) * math.sin(la2))
    return math.degrees(la2), (math.degrees(lo2) + 540) % 360 - 180


def bearing_between(lat1, lon1, lat2, lon2) -> float:
    la1, la2, dlo = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    y = math.sin(dlo) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(dlo)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def distance_km(lat1, lon1, lat2, lon2) -> float:
    la1, la2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)
