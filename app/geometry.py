"""Spatial association shared by camera ROIs and parking observations."""

from __future__ import annotations

import math
from collections.abc import Sequence


def vehicle_overlaps_region(bbox: Sequence[float], region: Sequence[float]) -> bool:
    """Require substantial overlap with the smaller box, including a vehicle obscuring a small ROI."""
    if len(bbox) != 4 or len(region) != 4 or not all(math.isfinite(v) for v in (*bbox, *region)):
        return False
    x1, y1, x2, y2 = bbox
    a, b, c, d = region
    smaller_area = min((x2 - x1) * (y2 - y1), (c - a) * (d - b))
    if x2 <= x1 or y2 <= y1 or c <= a or d <= b or smaller_area <= 0:
        return False
    overlap = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
    return overlap / smaller_area >= 0.25
