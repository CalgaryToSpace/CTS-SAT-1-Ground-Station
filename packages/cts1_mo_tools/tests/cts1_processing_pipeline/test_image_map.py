from __future__ import annotations

import io
from datetime import timedelta

import numpy as np
from cts1_mo_tools.cts1_processing_pipeline.orbit import ephemeris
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


def test_polar_stereographic_matches_epsg() -> None:
    # EPSG Guidance Note 7-2's worked example (Polar Stereographic variant B):
    # true scale at 71 S, origin 70 E -- with 0 E as EPSG:3031 has, rotated.
    image_map._POLAR["test"] = (-71.0, 70.0)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    try:
        x, y = image_map.polar_xy_m(np.array(-75.0), np.array(120.0), "test")
        assert abs(6_000_000 + float(x) - 7_255_380.79) < 0.01
        assert abs(6_000_000 + float(y) - 7_053_389.56) < 0.01
    finally:
        del image_map._POLAR["test"]  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    for projection, lats in (("arctic", (30, 90)), ("antarctic", (-90, -30))):
        lat = np.linspace(*lats, 50)
        lon = np.linspace(-179, 179, 50)
        back_lat, back_lon = image_map.polar_lat_lon_deg(
            *image_map.polar_xy_m(lat, lon, projection), projection
        )
        assert np.allclose(back_lat, lat, atol=1e-9)
        assert np.allclose(back_lon[np.abs(lat) < 90], lon[np.abs(lat) < 90], atol=1e-9)


def test_polar_footprint_is_in_metres_and_hemisphere() -> None:
    # At the GNSS fix (9 N) it's on neither polar map: wrong hemisphere for
    # the Antarctic one, and outside the Arctic one's square.
    camera = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (0, 0, 0))
    assert camera is not None
    assert image_map.footprint_bounds(camera, 0.0, "antarctic") is None
    assert image_map.footprint_bounds(camera, 0.0, "arctic") is None
    assert image_map.footprint_bounds(camera, 0.0) is not None

    # Minutes later, over the Arctic: around the point below, in metres.
    times = [GNSS_FIX_AT + timedelta(minutes=m) for m in range(100)]
    eph = ephemeris(TLE_HISTORY, times)
    i = next(i for i, lat in enumerate(eph["latitude_deg"]) if lat > 75)
    camera = image_map.camera_at(TLE_HISTORY, times[i], (0, 0, 0))
    assert camera is not None
    bounds = image_map.footprint_bounds(camera, 0.0, "arctic")
    assert bounds is not None
    south, west, north, east = bounds
    x, y = image_map.polar_xy_m(
        np.array(eph["latitude_deg"][i]), np.array(eph["longitude_deg"][i]), "arctic"
    )
    assert west < float(x) < east
    assert south < float(y) < north
    assert 300_000 < north - south < 700_000
    assert image_map.footprint_bounds(camera, 0.0, "antarctic") is None


def test_night_images_go_on_the_ground_when_asked() -> None:
    night = image_map._geometry(TLE_HISTORY, GNSS_FIX_AT, None, -10.0)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    ground = image_map._geometry(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        TLE_HISTORY, GNSS_FIX_AT, None, -10.0, night_on_ground=True
    )
    day = image_map._geometry(TLE_HISTORY, GNSS_FIX_AT, None, 10.0)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    assert night is not None
    assert ground is not None
    assert day is not None
    assert night[1] == image_map.AURORA_HEIGHT_M
    assert ground[1] == day[1] == 0.0
    assert "ground=1" in image_map.image_map_overlay_url("k", night_on_ground=True)
    assert "ground" not in image_map.image_map_overlay_url("k")
