from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history import (
    pipeline as source_step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui import plan_list_page, plan_ops
from cts1_mo_tools.cts1_processing_pipeline.web_ui.overpasses import (
    RAO,
    Tle,
    _LookAngleCalculator,  # pyright: ignore[reportPrivateUsage]
    cached_overpasses,
    compass_direction,
    compute_overpasses,
    load_latest_tle,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui.plan_list_page import (
    pass_rows,
    timeline_option,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui.plan_ops import pass_key
from cts1_mo_tools.cts1_processing_pipeline.web_ui.plan_ops_page import (
    passes_at,
)

# FrontierSat's TLE from 2026-09-25, as a row of `tle_history.parquet`:
# 1 69015U 26100AM  26267.70358655  .00007751  00000-0  33174-3 0  9993
# 2 69015  97.3863 163.9374 0009690  60.6092 299.6112 15.23036761 21961
TLE_EPOCH = datetime(2026, 9, 24, 16, 53, 9, 878000, tzinfo=UTC)
TLE_ROW: dict[str, Any] = {
    "norad_id": 69015,
    "epoch": TLE_EPOCH,
    "inclination": 97.3863,
    "raan": 163.9374,
    "eccentricity": 0.0009690,
    "arg_perigee": 60.6092,
    "mean_anomaly": 299.6112,
    "mean_motion": 15.23036761,
    "mean_motion_dot": 0.00007751,
    "bstar": 0.00033174,
    "intl_designator": "26100AM",
    "altitude_km": 500.0,
}
TLE = Tle(TLE_ROW)
START = datetime(2026, 9, 25, 12, 0, tzinfo=UTC)


def _write_tle_history(data_dir: Path, rows: list[dict[str, Any]]) -> None:
    pl.DataFrame(rows, schema=source_step_1_pipeline.TLE_HISTORY_SCHEMA).write_parquet(
        data_dir / source_step_1_pipeline.OUTPUT_FILENAME
    )


def test_load_latest_tle_picks_latest_epoch_for_the_norad_id(tmp_path: Path) -> None:
    newer = {**TLE_ROW, "epoch": TLE_EPOCH + timedelta(days=1)}
    other_sat = {**TLE_ROW, "norad_id": 1, "epoch": TLE_EPOCH + timedelta(days=2)}
    _write_tle_history(tmp_path, [newer, TLE_ROW, other_sat])

    assert load_latest_tle(tmp_path, "69015").epoch == TLE_EPOCH + timedelta(days=1)


def test_load_latest_tle_before(tmp_path: Path) -> None:
    newer = {**TLE_ROW, "epoch": TLE_EPOCH + timedelta(days=1)}
    _write_tle_history(tmp_path, [newer, TLE_ROW])
    before = TLE_EPOCH + timedelta(hours=1)
    assert load_latest_tle(tmp_path, "69015", before=before).epoch == TLE_EPOCH
    with pytest.raises(LookupError, match="before"):
        load_latest_tle(tmp_path, "69015", before=TLE_EPOCH - timedelta(hours=1))


def test_passes_at_repredicts_old_passes(tmp_path: Path) -> None:
    # A newer TLE that's wrong for START's passes: they must use TLE_ROW.
    bogus = {**TLE_ROW, "epoch": START + timedelta(days=30), "raan": 0.0}
    _write_tle_history(tmp_path, [TLE_ROW, bogus])
    p = compute_overpasses(TLE, RAO, START, START + timedelta(hours=12))[0]
    key = pass_key(p.aos)
    no_pass = pass_key(p.los + timedelta(minutes=20))
    no_tle = pass_key(TLE_EPOCH - timedelta(days=1))
    assert passes_at(tmp_path, {key, no_pass, no_tle}) == {key: p}


def test_uplink_pass_rows(tmp_path: Path) -> None:
    _write_tle_history(tmp_path, [TLE_ROW])
    p = compute_overpasses(TLE, RAO, START, START + timedelta(hours=12))[0]
    key = pass_key(p.aos)
    noted = pass_key(p.aos + timedelta(days=1))  # Notes only; not predicted.
    store = plan_ops.PlanOpsStore(tmp_path / plan_ops.DB_FILENAME)
    row = dict(plan_ops.FIELD_DEFAULTS, uplink_aos=key, telecommand="CTS1+a()!")
    store.add([row, {**row, "repeat": "2", "random": "0"}], "alice")
    store.add([{"uplink_aos": None, "telecommand": "CTS1+later()!"}], "alice")
    store.set_pass_note(noted, "summary", "Just notes", "alice")

    rows = {r["key"]: r for r in pass_rows(tmp_path, p.los + timedelta(hours=1))}
    assert rows.keys() == {key, noted}  # Not "Uplink later".
    assert rows[key]["status"] == "Past"
    assert rows[key]["max_elevation"] == round(p.max_elevation_deg)
    assert rows[key]["agenda_lock"] == plan_ops.AGENDA_LOCK_VALUES[0]
    # The first command's 5 copies, a once + 5 random, a twice.
    # The two rows run the same telecommand: one action, at two tssents.
    counts = ("rows", "actions", "exec", "uplink")
    assert tuple(rows[key][c] for c in counts) == (2, 2, 3, 13)
    assert rows[noted]["summary"] == "Just notes"
    assert rows[noted]["status"] == "Upcoming"
    assert (rows[noted]["rows"], rows[noted]["uplink"]) == (0, 0)
    # "At once" rows aren't on the timeline; the uplink window is.
    assert rows[key]["uplink_ms"] == [
        rows[key]["aos_ms"],
        int(p.los.timestamp() * 1000),
    ]
    assert (rows[key]["singles"], rows[noted]["uplink_ms"]) == ([], None)


def test_timeline_option() -> None:
    aos = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)
    single = dict(plan_ops.FIELD_DEFAULTS, telecommand="CTS1+a()!")
    interval = {**single, "mode": "Interval", "interval": "5m"}
    commands = [
        {**single, "tsexec_start": "2026-12-10 09:00:00"},
        {**single, "tsexec_start": "2026-12-10 09:00:00", "telecommand": "<b>"},
        {
            **interval,
            "tsexec_start": "2026-12-10 10:00:00",
            "tsexec_end": "2026-12-10 11:00:00",
        },
        {**interval, "tsexec_start": "2026-12-10 10:00:00"},  # No end: left out.
    ]
    row: dict[str, Any] = {
        "status": "Past",
        "aos": "2026-12-10 08:00Z",
        "los": "08:10Z",
        "aos_ms": int(aos.timestamp() * 1000),
        "uplink_ms": [
            int(aos.timestamp() * 1000),
            int(aos.timestamp() * 1000) + 600_000,
        ],
        **plan_list_page._timeline_items(commands),  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
    }
    option = timeline_option([row], aos, 1, [])
    uplink, intervals, singles, _ = (s["data"] for s in option["series"])
    assert [d["value"][2] for d in uplink] == [0]
    assert len(intervals) == 1
    assert intervals[0]["value"][1] - intervals[0]["value"][0] == 3_600_000
    assert len(singles) == 1  # The two at 09:00 together, HTML escaped.
    assert "CTS1+a()!<br>&lt;b&gt;" in singles[0]["tip"]
    # The last `past` past passes, then every upcoming one.
    rows: list[dict[str, Any]] = [
        {**row, "aos_ms": row["aos_ms"] + i, "aos": str(i), "status": status}
        for i, status in enumerate(["Past"] * 3 + ["In progress", "Upcoming"])
    ]
    assert timeline_option(rows, aos, 2, [])["yAxis"]["data"] == ["1", "2", "3", "4"]
    assert timeline_option(rows, aos, 0, [])["yAxis"]["data"] == ["3", "4"]
    assert len(timeline_option(rows, aos, 25, [])["yAxis"]["data"]) == 5  # All.
    # The axis reaches "now", however long after (or before) the passes.
    for now in (aos + timedelta(days=30), aos - timedelta(days=30)):
        axis = timeline_option([row], now, 1, [])["xAxis"]
        assert axis["min"] <= int(now.timestamp() * 1000) <= axis["max"]
        assert axis["min"] <= row["aos_ms"] <= axis["max"]
    # Reboots only within the time shown.
    ms = row["aos_ms"]
    reboot_lines = timeline_option([row], aos, 1, [[ms + 1, "in"], [ms - 1, "out"]])[
        "series"
    ][3]["markLine"]["data"]
    assert reboot_lines == [{"xAxis": ms + 1, "tip": "in"}]


def test_load_latest_tle_raises_without_history(tmp_path: Path) -> None:
    with pytest.raises(LookupError):
        load_latest_tle(tmp_path, "69015")
    _write_tle_history(tmp_path, [{**TLE_ROW, "norad_id": 1}])
    with pytest.raises(LookupError):
        load_latest_tle(tmp_path, "69015")


def test_tle_lines() -> None:
    line1, line2 = TLE.lines()
    assert line1.startswith("1 69015U")
    assert "26267.70358655" in line1
    assert line2.startswith(
        "2 69015  97.3863 163.9374 0009690  60.6092 299.6112 15.2303676"
    )


def test_compute_overpasses_over_rao() -> None:
    passes = compute_overpasses(TLE, RAO, START, START + timedelta(days=2))

    # A ~97° sun-synchronous orbit gets ~6 passes/day over 51°N.
    assert 10 <= len(passes) <= 14
    calc = _LookAngleCalculator(TLE, RAO)
    for p in passes:
        assert p.aos < p.max_elevation_at < p.los
        assert timedelta(minutes=1) < p.duration < timedelta(minutes=15)
        assert 0 < p.max_elevation_deg <= 90
        # AOS/LOS are refined to the horizon crossing itself.
        assert abs(calc.elevation_at(p.aos)) < 0.01
        assert abs(calc.elevation_at(p.los)) < 0.01
        assert calc.elevation_at(p.aos - timedelta(seconds=5)) < 0
        assert calc.elevation_at(p.los + timedelta(seconds=5)) < 0
    assert passes == sorted(passes, key=lambda p: p.aos)


def test_min_elevation_filters_and_shortens_passes() -> None:
    end = START + timedelta(days=2)
    horizon = compute_overpasses(TLE, RAO, START, end)
    above_30 = compute_overpasses(TLE, RAO, START, end, min_elevation_deg=30)

    assert 0 < len(above_30) < len(horizon)
    for p in above_30:
        assert p.max_elevation_deg >= 30
        matching = next(h for h in horizon if h.aos < p.aos and p.los < h.los)
        assert abs(matching.max_elevation_deg - p.max_elevation_deg) < 0.1


def test_pass_in_progress_at_start_is_reported_whole() -> None:
    first = compute_overpasses(TLE, RAO, START, START + timedelta(days=1))[0]
    mid_pass = first.aos + first.duration / 2

    passes = compute_overpasses(TLE, RAO, mid_pass, mid_pass + timedelta(hours=1))

    assert abs(passes[0].aos - first.aos) < timedelta(seconds=0.1)
    assert abs(passes[0].los - first.los) < timedelta(seconds=0.1)


def test_cached_overpasses_match_uncached_mid_hour_window() -> None:
    # Mid-pass and mid-hour at both ends, so the hourly window's trimmed.
    first = compute_overpasses(TLE, RAO, START, START + timedelta(days=1))[0]
    start = first.aos + first.duration / 2
    end = start + timedelta(hours=20, minutes=17)

    expected = compute_overpasses(TLE, RAO, start, end)
    cached = cached_overpasses(TLE, RAO, start, end)

    assert len(cached) == len(expected)
    for got, want in zip(cached, expected, strict=True):
        assert abs(got.aos - want.aos) < timedelta(seconds=0.1)
        assert abs(got.los - want.los) < timedelta(seconds=0.1)
    assert cached_overpasses(TLE, RAO, start, end) == cached


@pytest.mark.parametrize(
    ("azimuth", "expected"),
    [(0, "N"), (11, "N"), (12, "NNE"), (90, "E"), (200, "SSW"), (350, "N")],
)
def test_compass_direction(azimuth: float, expected: str) -> None:
    assert compass_direction(azimuth) == expected
