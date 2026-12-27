"""World coastlines, and where a ground track crosses them.

`coastline_50m.npz` is Natural Earth's 1:50m coastline (public domain:
`geojson/ne_50m_coastline.geojson` from github.com/nvkelso/natural-earth-vector),
its lines' (longitude, latitude) vertices as float32 with a NaN row between
lines. Lines are split at the antimeridian.
"""

from functools import cache
from pathlib import Path
from typing import Final

import numpy as np

__all__ = ["COASTLINE_PATH", "track_crossings"]

COASTLINE_PATH: Final = Path(__file__).with_name("coastline_50m.npz")


def _cells(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """The 1° grid cell of each (longitude, latitude), as one int."""
    return (
        (np.floor(lat).astype(np.int64) + 91) * 362
        + np.floor(lon).astype(np.int64)
        + 181
    )


@cache
def _segments() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(segment starts, ends: (n, 2) longitude, latitude; grid cells sorted,
    the segment in each): every segment listed in each cell its bounding box
    touches, and those cells' neighbours, so a track step under 1° long need
    only look in its start's cell."""
    with np.load(COASTLINE_PATH) as f:
        pts = f["lon_lat"].astype(np.float64)
    a, b = pts[:-1], pts[1:]
    keep = ~(np.isnan(a).any(axis=1) | np.isnan(b).any(axis=1))
    a, b = a[keep], b[keep]
    lo = np.floor(np.minimum(a, b)).astype(np.int64) - 1
    hi = np.floor(np.maximum(a, b)).astype(np.int64) + 1
    span = hi - lo + 1  # Cells across, in lon and lat.
    n = span[:, 0] * span[:, 1]
    seg = np.repeat(np.arange(len(a)), n)
    total = int(n.sum())
    k = np.arange(total) - np.repeat(np.cumsum(n) - n, n)  # Index in its box.
    lon = lo[seg, 0] + np.mod(k, span[seg, 0])
    lat = lo[seg, 1] + np.floor_divide(k, span[seg, 0])
    cells = _cells(lon + 0.5, lat + 0.5)
    order = np.argsort(cells, kind="stable")
    return a, b, cells[order], seg[order]


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def track_crossings(
    lat_deg: np.ndarray, lon_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the track through points (`lat_deg`, `lon_deg`, NaN for none)
    crosses a coastline: (fractional index along the track, latitude,
    longitude), in track order. Steps of 1° or more (e.g. over the
    antimeridian) are skipped; the crossing is in plate carrée, which is
    exact enough over a step of a few km."""
    a, b, cells, seg_of = _segments()
    p = np.stack([lon_deg, lat_deg], axis=1)[:-1]
    r = np.stack([lon_deg, lat_deg], axis=1)[1:] - p
    ok = np.all(np.abs(r) < 1, axis=1)  # Also False for NaN.
    step = np.flatnonzero(ok)
    c = _cells(p[step, 0], p[step, 1])
    first, last = np.searchsorted(cells, c, "left"), np.searchsorted(cells, c, "right")
    n = last - first
    step = np.repeat(step, n)
    seg = seg_of[np.repeat(first - np.cumsum(n) + n, n) + np.arange(n.sum())]
    p, r, q, s = p[step], r[step], a[seg], b[seg] - a[seg]
    denom = _cross(r, s)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(q - p, s) / denom
        u = _cross(q - p, r) / denom
    hit = (denom != 0) & (t >= 0) & (t < 1) & (u >= 0) & (u <= 1)
    # A step can cross two segments' shared vertex: keep one per step.
    at = np.unique(step[hit] + t[hit])
    i = at.astype(np.int64)
    f = at - i
    lat = lat_deg[i] + f * (lat_deg[i + 1] - lat_deg[i])
    lon = lon_deg[i] + f * (lon_deg[i + 1] - lon_deg[i])
    return at, lat, lon
