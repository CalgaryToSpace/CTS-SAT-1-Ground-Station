from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline.web_ui import time_series_page
from cts1_mo_tools.cts1_processing_pipeline.web_ui.data import BEACON_TIME_COLUMN
from cts1_mo_tools.cts1_processing_pipeline.web_ui.export_tables import TableSpec

SPEC = TableSpec(
    key="t",
    step="",
    description="",
    filename="t.parquet",
    time_column="at",
    has_packet_type=False,
)


def _write(tmp_path: Path, n: int) -> None:
    pl.DataFrame(
        {
            "at": pl.datetime_range(
                datetime(2026, 1, 1, tzinfo=UTC),
                datetime(2026, 1, 1, tzinfo=UTC) + (n - 1) * pl.duration(seconds=1),
                "1s",
                eager=True,
            ).reverse(),
            "volts": pl.Series(range(n), dtype=pl.Float64),
            "mode": ["A"] * n,
            "empty": pl.Series([None] * n, dtype=pl.Int32),
            "blob": [b"x"] * n,
        }
    ).write_parquet(tmp_path / "t.parquet")


def test_plottable_columns(tmp_path: Path) -> None:
    _write(tmp_path, 5)
    assert time_series_page.plottable_columns(SPEC, tmp_path) == ["mode", "volts"]
    assert time_series_page.plottable_columns(SPEC, tmp_path / "missing") == []


def test_load_series_window_sort_and_thin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, 10)
    df = time_series_page.load_series(
        SPEC,
        tmp_path,
        ["volts"],
        start=datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC),
        end=datetime(2026, 1, 1, 0, 0, 5, tzinfo=UTC),
    )
    assert df.columns == [BEACON_TIME_COLUMN, "volts"]
    assert df[BEACON_TIME_COLUMN].is_sorted()
    assert df.height == 4

    monkeypatch.setattr(time_series_page, "MAX_POINTS_PER_SOURCE", 3)
    df = time_series_page.load_series(SPEC, tmp_path, ["volts"], start=None, end=None)
    assert df.height <= 3


def test_load_fields_merges_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, 4)
    monkeypatch.setitem(time_series_page.SOURCES, "a", SPEC)
    monkeypatch.setitem(time_series_page.SOURCES, "b", SPEC)
    df = time_series_page.load_fields(
        ["a: volts", "b: mode"], tmp_path, start=None, end=None
    )
    assert df.columns == [BEACON_TIME_COLUMN, "a: volts", "b: mode"]
    assert df.height == 8
    assert df[BEACON_TIME_COLUMN].is_sorted()


def test_field_tree_nodes() -> None:
    nodes = time_series_page.field_tree_nodes(["a: x", "a: y", "b: z: w"])
    assert [n["label"] for n in nodes] == ["a (2)", "b (1)"]
    assert nodes[1]["children"] == [{"id": "b: z: w", "label": "z: w"}]
    assert not nodes[0]["selectable"]


def test_presets_name_known_sources() -> None:
    for charts in time_series_page.CHART_PRESETS.values():
        for fields, right in charts:
            assert set(right) <= set(fields)
            for field in fields:
                assert field.split(": ", 1)[0] in time_series_page.SOURCES


def test_resolve_preset_drops_missing_fields() -> None:
    preset = time_series_page.resolve_preset(
        "Power",
        ["beacon: eps_battery_percent", "beacon: eps_mode"],
    )
    assert preset == [
        (["beacon: eps_battery_percent"], ["beacon: eps_battery_percent"]),
        (["beacon: eps_mode"], []),
    ]


def test_is_useful() -> None:
    assert time_series_page.is_useful("beacon: obc_temperature_C")
    assert not time_series_page.is_useful("beacon: packet_id")
    assert time_series_page.is_useful("tle_history: altitude_km")
    assert not time_series_page.is_useful("raw_packets: audio_url")


def test_load_fields_blanks_sentinel_temperatures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pl.DataFrame(
        {
            "at": [datetime(2026, 1, 1, h, tzinfo=UTC) for h in range(3)],
            "board_temperature_c": [12.5, -99.0, 20.0],
        }
    ).write_parquet(tmp_path / "t.parquet")
    monkeypatch.setitem(time_series_page.SOURCES, "mpi_frames", SPEC)
    df = time_series_page.load_fields(
        ["mpi_frames: board_temperature_c"], tmp_path, start=None, end=None
    )
    assert df["mpi_frames: board_temperature_c"].to_list() == [12.5, None, 20.0]
    # Beacon limits mirror the Beacon Data page's chart specs.
    assert time_series_page.VALID_RANGES["beacon: eps_battery_temperature_0_C"] == (
        None,
        300.0,
    )
    assert time_series_page.VALID_RANGES["beacon: mpi_last_temperature_C"] == (
        -90.0,
        100.0,
    )
