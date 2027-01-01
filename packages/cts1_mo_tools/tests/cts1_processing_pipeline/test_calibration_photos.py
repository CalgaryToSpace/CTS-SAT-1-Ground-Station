from datetime import timedelta
from typing import Any

import numpy as np
import pytest
from cts1_mo_tools import adcs_pointing as pointing
from cts1_mo_tools.cts1_processing_pipeline.web_ui import coastline, plan_ops
from cts1_mo_tools.cts1_processing_pipeline.web_ui.plan_ops import (
    CALIBRATION_ATTITUDES,
    MIN_SUN_TRACKING_SEC,
    XYZ_WHEEL_MODE_COMMAND,
    calibration_photo_rows,
    parse_stored_time,
)

from .test_overpasses import TLE, TLE_EPOCH

SUEZ = (29.95, 32.55)
DAYS = timedelta(days=2)


def _times(rows: list[dict[str, Any]], prefix: str) -> list[float]:
    """Seconds after the first row, of the rows whose telecommand starts so."""
    t0 = parse_stored_time(rows[0]["tsexec_start"])
    return [
        (parse_stored_time(r["tsexec_start"]) - t0).total_seconds()
        for r in rows
        if r["telecommand"].startswith(prefix)
    ]


def test_calibration_photo_rows() -> None:
    info: list[dict[str, Any]] = []
    rows = calibration_photo_rows(
        TLE.to_satkit(), TLE_EPOCH, TLE_EPOCH + DAYS, places=[SUEZ], details=info
    )
    commands = [r["telecommand"] for r in rows]
    assert commands[0] == XYZ_WHEEL_MODE_COMMAND
    assert commands[1] == "CTS1+adcs_set_commanded_attitude_angles(0,0,0)"
    assert commands[2] == "CTS1+camera_setup()"
    assert all("camera_capture_v3" in c for c in commands[3:6])
    assert commands[6] == pointing.SUN_TRACKING_MODE_COMMAND
    assert len(rows) == 7
    # Mode 5, the attitude 5 s later, settled 8 min before the first of 3
    # photos 20 s apart (setup 10 s before it), centred on the closest.
    assert _times(rows, "CTS1+adcs")[:2] == [0, 5]
    assert _times(rows, "CTS1+camera_setup") == [475]
    assert _times(rows, "CTS1+exec_blob") == [485, 505, 525]
    centre = parse_stored_time(rows[4]["tsexec_start"])
    assert abs((centre - info[0]["at"]).total_seconds()) < 1
    assert info[0]["off_boresight_deg"] >= 0
    assert "Calibration photo 2/3 at (0, 0, 0): (29.95, 32.55)" in rows[4]["notes"]


def test_boresight_geometry() -> None:
    """Straight down sees the point below; positive pitch looks forward,
    positive roll left; yaw doesn't move the boresight."""
    start = TLE_EPOCH + timedelta(hours=1)
    _, eph = plan_ops._ephemeris(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        TLE.to_satkit(), start, start + timedelta(minutes=10), magnetic=False
    )
    i, ahead = 300, 360  # A minute on: ~430 km forward along the track.
    below = (float(eph.latitude_deg[i]), float(eph.longitude_deg[i]))
    later = (float(eph.latitude_deg[ahead]), float(eph.longitude_deg[ahead]))

    def off(place: tuple[float, float], rpy: tuple[float, float, float]) -> float:
        return float(
            plan_ops._boresight_off_deg(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                TLE.to_satkit(), start, start + timedelta(minutes=10), place, rpy
            )[1][i]
        )

    assert off(below, (0, 0, 0)) < 0.5
    assert off(below, (0, 0, 30)) == pytest.approx(off(below, (0, 0, 0)))
    assert off(later, (0, 30, 0)) < off(later, (0, -30, 0)) - 30
    # Left of track: the cross product of up and forward.
    r = [pointing.geodetic_to_ecef_m(*p, 0.0) for p in (below, later)]
    forward = (r[1] - r[0]) / np.linalg.norm(r[1] - r[0])
    up = r[0] / np.linalg.norm(r[0])
    left_m = r[0] + 200_000 * np.cross(up, forward)
    left = (
        float(np.degrees(np.arcsin(left_m[2] / np.linalg.norm(left_m)))),
        float(np.degrees(np.arctan2(left_m[1], left_m[0]))),
    )
    assert off(left, (20, 0, 0)) < off(left, (-20, 0, 0)) - 30


def test_calibration_presets_and_options() -> None:
    tle = TLE.to_satkit()
    # Every preset plans, and says its attitude; yaw's sign is unverified.
    for rpy, *_ in CALIBRATION_ATTITUDES.values():
        rows = calibration_photo_rows(
            tle, TLE_EPOCH, TLE_EPOCH + DAYS, places=[SUEZ], rpy_deg=rpy
        )
        hold = rows[1]
        assert hold["telecommand"].endswith(f"({rpy[0]:g},{rpy[1]:g},{rpy[2]:g})")
        assert ("unverified" in hold["notes"]) == bool(rpy[2])
    # By day only.
    info: list[dict[str, Any]] = []
    calibration_photo_rows(
        tle,
        TLE_EPOCH,
        TLE_EPOCH + DAYS,
        places=[SUEZ],
        daylight_only=True,
        details=info,
    )
    assert info[0]["sun_at_place_deg"] >= 0
    # v2: a setup before every photo; daily folders get their directory made.
    rows = calibration_photo_rows(
        tle,
        TLE_EPOCH,
        TLE_EPOCH + DAYS,
        places=[SUEZ],
        capture_blob="camera_capture_v2",
        daily_folders=True,
    )
    assert sum(r["telecommand"] == "CTS1+camera_setup()" for r in rows) == 3
    assert any("fs_make_directory(camera/" in r["telecommand"] for r in rows)


def test_calibration_several_places_and_problems() -> None:
    tle = TLE.to_satkit()
    rows = calibration_photo_rows(
        tle, TLE_EPOCH, TLE_EPOCH + DAYS, places=[SUEZ, (25.0, -112.0)]
    )
    modes = [
        (parse_stored_time(r["tsexec_start"]), r["telecommand"][-4])
        for r in rows
        if "control_mode" in r["telecommand"]
    ]
    assert [m for _, m in modes] == ["5", "6", "5", "6"]
    # The second waits out the sun tracking hysteresis.
    assert (modes[2][0] - modes[1][0]).total_seconds() >= MIN_SUN_TRACKING_SEC

    problems: list[str] = []
    info: list[dict[str, Any]] = []
    rows = calibration_photo_rows(
        tle,
        TLE_EPOCH,
        TLE_EPOCH + timedelta(minutes=3),
        places=[SUEZ],
        problems=problems,
        details=info,
    )
    assert rows == []
    assert "never sees it" in problems[0]
    assert info == [{}]
    with pytest.raises(ValueError, match="never sees it"):
        calibration_photo_rows(
            tle, TLE_EPOCH, TLE_EPOCH + timedelta(minutes=3), places=[SUEZ]
        )
    with pytest.raises(ValueError, match="Settling"):
        calibration_photo_rows(
            tle, TLE_EPOCH, TLE_EPOCH + DAYS, places=[SUEZ], settle_sec=10
        )
    with pytest.raises(ValueError, match="over 90"):
        calibration_photo_rows(
            tle, TLE_EPOCH, TLE_EPOCH + DAYS, places=[SUEZ], rpy_deg=(0, 95, 0)
        )
    with pytest.raises(ValueError, match="No places"):
        calibration_photo_rows(tle, TLE_EPOCH, TLE_EPOCH + DAYS, places=[])


def test_track_crossings() -> None:
    # Due north along 32° E crosses Egypt's coast (Lake Manzala's bar) once
    # or a few times near 31.3° N; due east along 0° N in the open Pacific,
    # never; NaN points break the track.
    lat = np.linspace(25, 35, 2001)
    at, c_lat, c_lon = coastline.track_crossings(lat, np.full_like(lat, 32.0))
    assert len(at) % 2 == 1  # Land to sea.
    assert np.all((c_lat > 31) & (c_lat < 31.6))
    assert np.allclose(c_lon, 32)
    assert np.allclose(c_lat, np.interp(at, np.arange(len(lat)), lat))
    lon = np.linspace(-170, -120, 2001)
    assert len(coastline.track_crossings(np.zeros_like(lon), lon)[0]) == 0
    lat[1000] = np.nan
    assert len(coastline.track_crossings(lat, np.full_like(lat, 32.0))[0]) == len(at)


def test_calibration_coast_passes() -> None:
    tle = TLE.to_satkit()
    spots = plan_ops.coastline_spots(
        tle, TLE_EPOCH, TLE_EPOCH + DAYS, daylight_only=True
    )
    assert spots
    assert all(abs(lat) <= plan_ops.COAST_MAX_LAT_DEG for _, lat, _ in spots)
    polar = plan_ops.coastline_spots(
        tle, TLE_EPOCH, TLE_EPOCH + DAYS, daylight_only=True, max_abs_lat_deg=90
    )
    assert set(spots) < set(polar)
    assert any(abs(lat) > plan_ops.COAST_MAX_LAT_DEG for _, lat, _ in polar)
    assert [t for t, _, _ in spots] == sorted(t for t, _, _ in spots)
    info: list[dict[str, Any]] = []
    rows = calibration_photo_rows(
        tle,
        TLE_EPOCH,
        TLE_EPOCH + DAYS,
        coast_passes=3,
        daylight_only=True,
        details=info,
    )
    assert len(info) == 3
    for d in info:
        assert (d["at"], d["lat"], d["lon"]) in spots
        assert d["sun_at_place_deg"] >= plan_ops.MIN_COAST_SUN_DEG
    modes = [r["telecommand"][-4] for r in rows if "control_mode" in r["telecommand"]]
    assert modes == ["5", "6"] * 3
    assert "coast at (" in rows[3]["notes"]
    # Run out: says so once, and stops.
    problems: list[str] = []
    info = []
    calibration_photo_rows(
        tle,
        TLE_EPOCH,
        TLE_EPOCH + timedelta(hours=3),
        coast_passes=50,
        problems=problems,
        details=info,
    )
    assert problems[-1] == "No more lit coastline crossings in the time range."
    assert problems[:-1] == [""] * (len(problems) - 1)
    assert info[-1] == {}
