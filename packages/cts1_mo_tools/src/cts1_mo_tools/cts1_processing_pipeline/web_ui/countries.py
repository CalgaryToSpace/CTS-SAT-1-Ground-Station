"""Which country a point is in, and a plain world map to wrap round a globe.

`countries_50m.npz` is Natural Earth's 1:50m countries (public domain:
`geojson/ne_50m_admin_0_countries.geojson` from
github.com/nvkelso/natural-earth-vector, borders as they hold de facto): every
ring's (longitude, latitude) vertices in 0.01 deg, each ring's length and
country, and the countries' names. Rings are split at the antimeridian.
"""

import io
from functools import cache
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image, ImageDraw

__all__ = ["place_text", "world_map_png"]

_COUNTRIES_PATH: Final = Path(__file__).with_name("countries_50m.npz")
_EARTH_RADIUS_KM: Final = 6371.0


@cache
def _rings() -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    """(each ring's (n, 2) longitude, latitude; its country's index; names)."""
    with np.load(_COUNTRIES_PATH) as f:
        points = f["lon_lat_centideg"] / 100
        ends = np.cumsum(f["ring_lengths"])
        return np.split(points, ends[:-1]), f["ring_country"], f["names"].tolist()


def _country_at(lat_deg: float, lon_deg: float) -> str | None:
    rings, country, names = _rings()
    owner = np.repeat(country, [len(r) - 1 for r in rings])
    a = np.concatenate([r[:-1] for r in rings])
    b = np.concatenate([r[1:] for r in rings])
    # Even-odd rule: edges crossed going east from the point.
    spans = (a[:, 1] > lat_deg) != (b[:, 1] > lat_deg)
    a, b, owner = a[spans], b[spans], owner[spans]
    at = a[:, 0] + (lat_deg - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    inside = np.bincount(owner[at > lon_deg], minlength=len(names)) % 2 == 1
    return names[int(np.argmax(inside))] if inside.any() else None


def place_text(lat_deg: float, lon_deg: float) -> str:
    """The country the point is in, or how far out at sea it is and from where:
    "Norway", or "At sea, 210 km from Norway"."""
    lon_deg = (lon_deg + 180) % 360 - 180
    if (inside := _country_at(lat_deg, lon_deg)) is not None:
        return inside
    rings, country, names = _rings()
    lon, lat = np.radians(np.concatenate(rings)).T
    lat0, lon0 = np.radians(lat_deg), np.radians(lon_deg)
    h = (
        np.sin((lat - lat0) / 2) ** 2
        + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    )
    nearest = int(np.argmin(h))
    km = 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(h[nearest]))
    name = names[int(np.repeat(country, [len(r) for r in rings])[nearest])]
    return f"At sea, {km:,.0f} km from {name}"


@cache
def world_map_png() -> bytes:
    """Every country's land and borders, in plate carrée (longitude -180 to
    180, north up)."""
    width, height = 4096, 2048
    image = Image.new("RGB", (width, height), "#16324f")
    draw = ImageDraw.Draw(image)
    for ring in _rings()[0]:
        xy = (ring * (1, -1) + (180, 90)) * (width / 360)
        draw.polygon(xy.ravel().tolist(), fill="#5d7a5a", outline="#dfe6da")
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return out.getvalue()
