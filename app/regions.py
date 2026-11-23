"""Validated normalized convex camera regions, compatible with rectangle configurations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraRegion:
    spot_id: str
    bbox: tuple[float, float, float, float] | None = None
    polygon: tuple[tuple[float, float], ...] | None = None

    def points(self, width=1, height=1):
        if self.polygon is not None:
            return np.array([(x * width, y * height) for x, y in self.polygon], dtype=np.float32)
        x1, y1, x2, y2 = self.bbox
        return np.array(
            [
                (x1 * width, y1 * height),
                (x2 * width, y1 * height),
                (x2 * width, y2 * height),
                (x1 * width, y2 * height),
            ],
            dtype=np.float32,
        )

    def validate(self):
        if (self.bbox is None) == (self.polygon is None):
            raise ValueError("Specify exactly one of bbox or polygon")
        if self.bbox is not None:
            if len(self.bbox) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in self.bbox):
                raise ValueError("Camera region coordinates must be finite numbers between 0 and 1")
            a, b, c, d = self.bbox
            if a >= c or b >= d:
                raise ValueError("Camera region must have positive width and height")
        else:
            if not 3 <= len(self.polygon) <= 8:
                raise ValueError("Polygon requires 3-8 vertices")
            if any(len(p) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in p) for p in self.polygon):
                raise ValueError("Polygon coordinates must be finite numbers between 0 and 1")
        points = self.points()

        def cross(a, b, c):
            return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

        for i in range(len(points)):
            a, b = points[i], points[(i + 1) % len(points)]
            for j in range(i + 1, len(points)):
                if j == i + 1 or (i == 0 and j == len(points) - 1):
                    continue
                c, d = points[j], points[(j + 1) % len(points)]
                if cross(a, b, c) * cross(a, b, d) <= 0 and cross(c, d, a) * cross(c, d, b) <= 0:
                    raise ValueError("Polygon edges cannot intersect")
        if cv2.contourArea(points) <= 1e-8 or not cv2.isContourConvex(points):
            raise ValueError("Region must be a non-self-intersecting convex polygon with positive area")

    def public(self):
        return {
            "spot_id": self.spot_id,
            **({"polygon": [list(p) for p in self.polygon]} if self.polygon is not None else {"bbox": list(self.bbox)}),
        }

    def contains(self, x, y):
        if self.bbox is not None:
            a, b, c, d = self.bbox
            return a <= x < c and b <= y < d
        return cv2.pointPolygonTest(self.points(), (float(x), float(y)), False) >= 0

    def overlaps(self, other):
        return cv2.intersectConvexConvex(self.points(), other.points())[0] > 1e-8

    def vehicle_overlap(self, box, width, height):
        a, b, c, d = box
        rectangle = np.array([(a, b), (c, b), (c, d), (a, d)], dtype=np.float32)
        points = self.points(width, height)
        smaller = min((c - a) * (d - b), cv2.contourArea(points))
        return smaller > 0 and cv2.intersectConvexConvex(points, rectangle)[0] / smaller >= 0.25


def plate_region(regions, plate, width, height):
    x = (plate.bbox[0] + plate.bbox[2]) / (2 * width)
    y = (plate.bbox[1] + plate.bbox[3]) / (2 * height)
    return next((r.spot_id for r in sorted(regions, key=lambda r: r.spot_id) if r.contains(x, y)), None)
