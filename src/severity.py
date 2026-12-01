"""Pure helpers for measuring potholes from segmentation masks (no ML imports, easy to test)."""
from __future__ import annotations
import numpy as np
from .config import SEVERITY_THRESHOLDS

LEVELS = ("minor", "moderate", "severe")


def polygon_area(poly) -> float:
    """Shoelace area of a polygon given as an (N, 2) array of x, y points."""
    p = np.asarray(poly, dtype=float)
    if p.ndim != 2 or len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def area_fraction(poly, height: int, width: int) -> float:
    """Share of the frame the pothole covers, between 0 and 1."""
    if height <= 0 or width <= 0:
        raise ValueError("image size must be positive")
    return min(1.0, polygon_area(poly) / float(height * width))


def severity(frac: float, thresholds=SEVERITY_THRESHOLDS) -> str:
    lo, hi = thresholds
    if frac < lo:
        return "minor"
    if frac < hi:
        return "moderate"
    return "severe"


def summarize(fracs) -> dict:
    """Count detections per severity level."""
    out = {k: 0 for k in LEVELS}
    for f in fracs:
        out[severity(f)] += 1
    return out
