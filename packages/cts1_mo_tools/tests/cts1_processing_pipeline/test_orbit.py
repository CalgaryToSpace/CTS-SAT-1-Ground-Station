from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline.orbit import (
    ephemeris,
    ground_moon_elevation_deg,
    ground_sun_elevation_deg,
    moon_phase,
)
from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history.pipeline import (  # noqa: E501
    TLE_HISTORY_SCHEMA,
)

# Two real consecutive TLEs, and a GNSS fix the satellite reported between
# them.
_EPOCH_BEFORE = datetime(2026, 10, 5, 22, 30, 27, 475200, tzinfo=UTC)
_EPOCH_AFTER = datetime(2026, 10, 6, 12, 41, 51, 514944, tzinfo=UTC)
_TLE_BEFORE = {
    "norad_id": 69015,
    "epoch": _EPOCH_BEFORE,
    "inclination": 97.38469696044922,
    "raan": 174.98910522460938,
    "eccentricity": 0.0008776999893598258,
    "arg_perigee": 27.310199737548828,
    "mean_anomaly": 332.8594055175781,
    "mean_motion": 15.23169593,
    "mean_motion_dot": 6.928e-05,
    "bstar": 0.00029581,
    "intl_designator": "26100AM",
    "altitude_km": 497.39,
}
_TLE_AFTER = {
    **_TLE_BEFORE,
    "epoch": _EPOCH_AFTER,
    "raan": 175.57080078125,
    "eccentricity": 0.0008688999805599451,
    "arg_perigee": 25.40719985961914,
    "mean_anomaly": 334.7590026855469,
    "mean_motion": 15.23175446,
    "mean_motion_dot": 5.847e-05,
    "bstar": 0.00025009,
}
TLE_HISTORY = pl.DataFrame([_TLE_BEFORE, _TLE_AFTER], schema=TLE_HISTORY_SCHEMA)
GNSS_FIX_AT = datetime(2026, 10, 6, 1, 42, 8, tzinfo=UTC)
_GNSS_FIX_LAT_LON = (9.422838, 133.620262)


def test_propagates_from_the_tle_right_before_each_time() -> None:
    later = _EPOCH_AFTER + timedelta(minutes=1)
    at_fix, at_later = ephemeris(TLE_HISTORY, [GNSS_FIX_AT, later]).rows(named=True)
    assert at_fix["tle_epoch"] == _EPOCH_BEFORE
    assert at_later["tle_epoch"] == _EPOCH_AFTER
    # Within ~1 km of where the satellite's own GNSS said it was.
    assert abs(at_fix["latitude_deg"] - _GNSS_FIX_LAT_LON[0]) < 0.02
    assert abs(at_fix["longitude_deg"] - _GNSS_FIX_LAT_LON[1]) < 0.02
    assert at_fix["sun_fraction"] == 1.0  # Mid-morning, local time.


def test_moon_phase() -> None:
    # December 2026's published phase times (UTC).
    for at, name, lit in (
        (datetime(2026, 12, 9, 0, 52, tzinfo=UTC), "New moon", 0),
        (datetime(2026, 12, 17, 5, 42, tzinfo=UTC), "First quarter", 0.5),
        (datetime(2026, 12, 24, 1, 28, tzinfo=UTC), "Full moon", 1),
        (datetime(2026, 12, 30, 18, 59, tzinfo=UTC), "Last quarter", 0.5),
    ):
        phase, fraction = moon_phase(at)
        assert phase.endswith(name)
        assert fraction == pytest.approx(lit, abs=0.01)


def test_moon_elevation_matches_the_sun_in_an_eclipse() -> None:
    # Greatest eclipse of 2026-08-12's total solar eclipse: Sun 26 deg up.
    at, lat, lon = datetime(2026, 8, 12, 17, 46, tzinfo=UTC), 65.2, -25.2
    moon = ground_moon_elevation_deg(at, lat, lon)
    assert moon == pytest.approx(26, abs=0.5)
    assert moon == pytest.approx(ground_sun_elevation_deg([at], lat, lon)[0], abs=0.4)
    assert ground_moon_elevation_deg(at, -lat, lon + 180) < 0  # Other side of Earth.


def test_times_keep_their_order_and_need_an_earlier_tle() -> None:
    too_early = _EPOCH_BEFORE - timedelta(days=1)
    times = [GNSS_FIX_AT + timedelta(seconds=10), too_early, GNSS_FIX_AT]
    result = ephemeris(TLE_HISTORY, times)
    assert result["time"].to_list() == times
    assert result["latitude_deg"][1] is None
    assert result["tle_epoch"][1] is None
    # Northbound: a bit further north 10 s later.
    assert result["latitude_deg"][0] > result["latitude_deg"][2]


def test_no_tles_means_no_positions() -> None:
    result = ephemeris(pl.DataFrame(schema=TLE_HISTORY_SCHEMA), [GNSS_FIX_AT])
    assert result.rows() == [(GNSS_FIX_AT, None, None, None, None)]
