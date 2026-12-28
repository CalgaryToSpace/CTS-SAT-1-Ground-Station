from __future__ import annotations

import io
from datetime import timedelta
from typing import TYPE_CHECKING

import numpy as np
from cts1_mo_tools import adcs_pointing as pointing
from cts1_mo_tools.cts1_processing_pipeline.orbit import ephemeris
from cts1_mo_tools.cts1_processing_pipeline.web_ui import image_map
from PIL import Image

from .test_orbit import (  # pyright: ignore[reportPrivateUsage]
    _GNSS_FIX_LAT_LON,  # pyright: ignore[reportPrivateUsage]
    GNSS_FIX_AT,
    TLE_HISTORY,
)

if TYPE_CHECKING:
    from pathlib import Path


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
    # The ADCS roll that, with `ROLL_OFFSET_DEG`, looks straight down.
    level = -image_map.ROLL_OFFSET_DEG
    nadir = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (level, 0, 0))
    pitched = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (level, 30, 0))
    rolled = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (level + 30, 0, 0))
    zero = image_map.camera_at(TLE_HISTORY, GNSS_FIX_AT, (0, 0, 0))
    assert nadir is not None
    assert pitched is not None
    assert rolled is not None
    assert zero is not None

    assert nadir.bore @ -up > 0.999
    # At zero attitude the camera looks `ROLL_OFFSET_DEG` left of the track.
    left_deg = np.degrees(np.arcsin(zero.bore @ -right_of_track))
    assert abs(left_deg - image_map.ROLL_OFFSET_DEG) < 0.1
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
            float(a[0]) for a in pointing.ecef_to_lat_lon_deg((point + offset)[None, :])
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


def test_magnetic_grid_lines() -> None:
    pole = image_map.DIPOLE_POLE_LAT_LON_DEG
    lines = [
        ("lat", -60),
        ("lat", 0),
        ("lat", 60),
        ("lon", -90),
        ("lon", 0),
        ("lon", 120),
    ]
    for (axis, value), segments in image_map.grid_lines("mercator", lines, pole):
        for segment in segments:  # split at the antimeridian
            assert np.all(np.abs(np.diff(np.array(segment)[:, 1])) < 180)
        about = np.array(
            [
                image_map.lat_lon_about_pole_deg(lat, lon, pole)
                for lat, lon in np.concatenate(segments)
            ]
        )
        assert np.allclose(about[:, 0 if axis == "lat" else 1], value, atol=1e-6)
    ((_, (arctic_80,)),) = image_map.grid_lines("arctic", [("lat", 80)], pole)
    north, east = np.array(arctic_80).T
    lat, _ = image_map.polar_lat_lon_deg(east, north, "arctic")
    assert np.all(lat > 70)


def test_magnetic_coordinates_follow_the_mag_convention() -> None:
    pole = image_map.DIPOLE_POLE_LAT_LON_DEG
    assert np.allclose(image_map.lat_lon_about_pole_deg(*pole, pole)[0], 90)
    # Longitude 0 is on the meridian through both poles, toward the Americas.
    lat, lon = image_map.lat_lon_about_pole_deg(0.0, pole[1], pole)
    assert np.isclose(lon, 0, atol=1e-6)
    assert np.isclose(lat, 90 - pole[0])


def test_geographic_grid_lines_are_the_usual_ones() -> None:
    pole = image_map.GEOGRAPHIC_POLE_LAT_LON_DEG
    lines = dict(image_map.grid_lines("mercator", [("lat", 45), ("lon", -100)], pole))
    lat45 = np.concatenate(lines["lat", 45])
    assert np.allclose(lat45[:, 0], 45)
    assert np.ptp(lat45[:, 1]) >= 358  # all the way round
    meridian = np.concatenate(lines["lon", -100])
    assert np.allclose(meridian[:, 1], -100)
    assert np.allclose([meridian[:, 0].min(), meridian[:, 0].max()], [-80, 80])


def test_grid_lines_get_closer_when_zoomed_in() -> None:
    pole = image_map.DIPOLE_POLE_LAT_LON_DEG
    calgary = (51.0, -114.1)

    def lats(view: set[tuple[str, int]]) -> set[int]:
        return {v for axis, v in view if axis == "lat"}

    def lons(view: set[tuple[str, int]]) -> set[int]:
        return {v for axis, v in view if axis == "lon"}

    wide = image_map.lines_in_view("mercator", calgary, 3, pole)
    assert lats(wide) == set(range(-80, 81, 10))
    assert lons(wide) == set(range(-150, 181, 30))
    close = image_map.lines_in_view("mercator", calgary, 8, pole)
    assert {57, 58, 59} <= lats(close)  # Calgary is about 58 deg magnetic
    assert lats(close) == set(range(min(lats(close)), 81))  # every 1, up to 80
    assert len(lons(close)) == 51
    assert lats(image_map.lines_in_view("arctic", (0.0, 0.0), 0, pole)) == set(
        range(10, 81, 10)
    )
    assert lats(image_map.lines_in_view("antarctic", (0.0, 0.0), 0, pole)) == set(
        range(-80, -9, 10)
    )


def _look(tmp_path: Path, adcs: str) -> image_map.CaptureLook:
    TLE_HISTORY.write_parquet(tmp_path / "tle_history.parquet")
    look = image_map.capture_look(tmp_path, GNSS_FIX_AT, f'{{"adcs":{adcs}}}', 30.0)
    assert look is not None
    return look


def test_capture_look_straight_down(tmp_path: Path) -> None:
    level = -image_map.ROLL_OFFSET_DEG
    look = _look(tmp_path, f'{{"ctrl_mode":5,"rpy_deg":[{level},0,0]}}')
    assert look.centre is not None
    assert np.allclose(look.centre[:2], look.satellite[:2], atol=0.3)
    assert look.ahead_left_deg == (0, 0)
    assert look.aurora_centre is None  # By day.
    assert look.target is None
    # The outline goes all the way round, its top edge left of the track.
    for edge, following in zip(
        look.edges, [*look.edges[1:], look.edges[0]], strict=True
    ):
        assert np.allclose(edge[-1], following[0])
    _, right_of_track, _ = _track()
    top, _, bottom, _ = (
        pointing.geodetic_to_ecef_m(*np.mean(edge, axis=0)) for edge in look.edges
    )
    assert (bottom - top) @ right_of_track > 300e3
    # The track runs through the satellite's ground point.
    assert np.allclose(look.track_before[0][:2], look.satellite[:2], atol=0.01)
    assert look.track_before[0] == look.track_after[0]


def test_capture_look_past_the_horizon(tmp_path: Path) -> None:
    look = _look(
        tmp_path,
        '{"ctrl_mode":7,"rpy_deg":[0,80,0],'
        '"target":{"lon_deg":-8.69,"lat_deg":65.33,"alt_m":92326}}',
    )
    assert look.centre is None
    assert look.target is not None
    assert abs(look.target[2] - 110e3) < 100
    assert sum(map(len, look.edges)) < 4 * 33  # Left open.
