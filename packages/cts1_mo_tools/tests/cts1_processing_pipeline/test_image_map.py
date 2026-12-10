from __future__ import annotations

import io
from datetime import timedelta

import numpy as np
from cts1_mo_tools.cts1_processing_pipeline.web_ui import image_map
from PIL import Image

from .test_orbit import (  # pyright: ignore[reportPrivateUsage]
    _GNSS_FIX_LAT_LON,  # pyright: ignore[reportPrivateUsage]
    GNSS_FIX_AT,
    TLE_HISTORY,
)


def _track() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors forward along the track, to its right, and up."""
    before, after = (
        image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT + timedelta(seconds=s), (0, 0, 0))
        for s in (-1, 1)
    )
    assert before is not None
    assert after is not None
    up = after.position / np.linalg.norm(after.position)
    forward = after.position - before.position
    forward -= (forward @ up) * up
    forward /= np.linalg.norm(forward)
    return forward, np.cross(forward, up), up


def test_camera_axes() -> None:
    forward, right_of_track, up = _track()
    nadir = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (0, 0, 0))
    pitched = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (0, 30, 0))
    rolled = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (30, 0, 0))
    assert nadir is not None
    assert pitched is not None
    assert rolled is not None

    assert nadir.bore @ -up > 0.999
    # The picture's right along the track (within Earth's rotation, ~4 deg).
    assert nadir.right @ forward > 0.99
    # Its top to the left of the track.
    assert nadir.down @ right_of_track > 0.99
    # Positive pitch looks forward; positive roll, left of the track.
    assert np.degrees(np.arcsin(pitched.bore @ forward)) > 29
    assert np.degrees(np.arcsin(rolled.bore @ -right_of_track)) > 29


def test_reproject_puts_the_left_of_the_picture_behind() -> None:
    camera = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (0, 0, 0))
    assert camera is not None
    bounds = image_map.footprint_bounds(camera, 0.0)
    assert bounds is not None
    south, west, north, east = bounds
    lat, lon = _GNSS_FIX_LAT_LON
    assert south < lat < north
    assert west < lon < east
    # About 475 x 355 km from ~500 km up, turned with the track.
    assert 3 < north - south < 6

    picture = Image.new("RGB", (640, 480), (0, 0, 255))
    picture.paste((255, 0, 0), (0, 0, 320, 480))  # left half red
    png = io.BytesIO()
    picture.save(png, "PNG")
    with Image.open(
        io.BytesIO(image_map.reproject(png.getvalue(), camera, 0.0, bounds))
    ) as out:
        rgba = np.asarray(out)
    height, width = rgba.shape[:2]

    def colour_at(offset: np.ndarray) -> tuple[int, ...]:
        point = camera.position * (1 - 450_000 / np.linalg.norm(camera.position))
        lat_deg, lon_deg = (
            float(a[0])
            for a in image_map._lat_lon_deg((point + offset)[None, :])  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        )
        x = (lon_deg - west) / (east - west) * (width - 1)
        y_of = image_map._mercator_y  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        y_n, y_s, y_p = (float(y_of(np.array([v]))[0]) for v in (north, south, lat_deg))
        y = (y_n - y_p) / (y_n - y_s) * (height - 1)
        return tuple(int(c) for c in rgba[round(y), round(x)])

    forward, _, _ = _track()
    assert colour_at(-80_000 * forward) == (255, 0, 0, 255)  # behind: left
    assert colour_at(80_000 * forward) == (0, 0, 255, 255)  # ahead: right
    assert rgba[0, 0, 3] == 0  # a corner of the bounds it didn't see
