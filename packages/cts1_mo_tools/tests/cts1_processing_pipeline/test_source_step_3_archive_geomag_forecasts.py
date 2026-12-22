"""Tests for source step 3 (archiving GFZ's geomagnetic forecasts, offline) and the
Space Weather page's charts of them."""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline.source_step_3_archive_geomag_forecasts import (  # noqa: E501
    pipeline as source_step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.source_step_3_archive_geomag_forecasts.pipeline import (  # noqa: E501
    parse_forecast,
    parse_history,
    score_forecasts,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui.space_weather_page import (
    index_chart_option,
    skill_chart_option,
)

_FORECAST_COLUMNS = "Time (UTC),minimum,0.25-quantile,median,0.75-quantile,maximum"
T0 = datetime(2026, 12, 20, 3, tzinfo=UTC)


def _forecast(median: float) -> pl.DataFrame:
    return parse_forecast(f"{_FORECAST_COLUMNS}\n20-12-2026 03:00,1,2,{median},4,5\n")


def test_parse_history() -> None:
    df = parse_history(
        {
            "datetime": ["2026-12-18T00:00:00Z", "2026-12-18T03:00:00Z"],
            "Kp": [0.333, 1.0],
        },
        "Kp",
    )
    assert df["time"].to_list() == [
        datetime(2026, 12, 18, 0, tzinfo=UTC),
        datetime(2026, 12, 18, 3, tzinfo=UTC),
    ]
    assert df["value"].to_list() == [0.333, 1.0]


def test_parse_forecast_csv_and_json_agree() -> None:
    rows = "20-12-2026 03:00,1,2,3,4,5\n20-12-2026 06:00,2,2,2,2,7.5\n"
    csv = f"{_FORECAST_COLUMNS}\n{rows}"
    json = (
        '{"Time (UTC)":{"0":"20-12-2026 03:00","1":"20-12-2026 06:00"},'
        '"minimum":{"0":1,"1":2},"0.25-quantile":{"0":2,"1":2},'
        '"median":{"0":3,"1":2},"0.75-quantile":{"0":4,"1":2},'
        '"maximum":{"0":5,"1":7.5}}'
    )
    from_csv, from_json = parse_forecast(csv), parse_forecast(json)
    assert from_csv.equals(from_json)
    assert from_csv.columns == ["time", "minimum", "median", "maximum"]
    assert from_csv["time"][1] == datetime(2026, 12, 20, 6, tzinfo=UTC)
    assert from_csv["maximum"].to_list() == [5.0, 7.5]


def test_run_appends_only_changed_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    medians = {"Kp": 3.0, "Hp30": 2.0, "Hp60": 1.0}

    def fetch(index: str) -> pl.DataFrame:
        return _forecast(medians[index])

    def no_kp_refresh(data_dir: Path) -> None:
        del data_dir  # offline: this test is about the forecast archive

    monkeypatch.setattr(source_step_3_pipeline, "fetch_forecast", fetch)
    monkeypatch.setattr(source_step_3_pipeline, "refresh_kp_history", no_kp_refresh)
    source_step_3_pipeline.run(data_dir=tmp_path)
    source_step_3_pipeline.run(data_dir=tmp_path)
    path = tmp_path / source_step_3_pipeline.OUTPUT_FILENAME
    assert pl.read_parquet(path).height == 3  # unchanged: not archived again

    medians["Kp"] = 4.0
    source_step_3_pipeline.run(data_dir=tmp_path)
    archive = pl.read_parquet(path)
    assert archive.schema == pl.Schema(source_step_3_pipeline.ARCHIVE_SCHEMA)
    kp = archive.filter(pl.col("index") == "Kp").sort("fetched_at")
    assert kp["median"].to_list() == [3.0, 4.0]


def test_run_skips_a_failed_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fetch(index: str) -> pl.DataFrame:
        if index == "Hp30":
            raise ConnectionError
        return _forecast(1.0)

    monkeypatch.setattr(source_step_3_pipeline, "fetch_forecast", fetch)
    source_step_3_pipeline.run(data_dir=tmp_path)
    archive = pl.read_parquet(tmp_path / source_step_3_pipeline.OUTPUT_FILENAME)
    assert sorted(archive["index"].unique()) == ["Hp60", "Kp"]


def test_score_forecasts() -> None:
    fetched = T0 - timedelta(hours=1)
    archive = pl.DataFrame(
        {
            "index": ["Kp"] * 4,
            "fetched_at": [fetched] * 4,
            # Leads -1h (left out), 1h and 2h (bin 0), and 4h (bin 3).
            "time": [
                T0 - timedelta(hours=2),
                T0,
                T0 + timedelta(hours=1),
                T0 + timedelta(hours=3),
            ],
            "minimum": [0.0, 1.0, 1.0, 1.0],
            "median": [9.0, 2.0, 3.0, 2.0],
            "maximum": [9.0, 3.0, 4.0, 2.5],
        },
        schema=source_step_3_pipeline.ARCHIVE_SCHEMA,
    )
    observed = pl.DataFrame(
        {
            "index": ["Kp"] * 4,
            "time": archive["time"],
            "value": [0.0, 3.0, 2.0, 3.0],
        }
    )
    scores = score_forecasts(archive, observed)
    assert scores["lead_hours"].to_list() == [0, 3]
    bin_0, bin_3 = scores.to_dicts()
    assert bin_0["points"] == 2
    assert bin_0["runs"] == 1
    assert bin_0["mae"] == pytest.approx(1.0)  # |2-3|, |3-2|
    assert bin_0["bias"] == pytest.approx(0.0)
    assert bin_0["in_band"] == pytest.approx(1.0)  # 3 in [1, 3], 2 in [1, 4]
    assert bin_3["mae"] == pytest.approx(1.0)
    assert bin_3["bias"] == pytest.approx(-1.0)
    assert bin_3["in_band"] == pytest.approx(0.0)  # 3 above [1, 2.5]


def test_chart_with_only_forecast() -> None:
    option = index_chart_option("Hp30", None, _forecast(3.0))
    spread = next(s for s in option["series"] if s["name"] == "forecast range")
    assert spread["data"][0][1] == 4.0  # max - min, stacked on the minimum


def test_skill_chart_gaps_where_an_index_has_no_score() -> None:
    scores = pl.DataFrame(
        {
            "index": ["Kp", "Hp30", "Hp30"],
            "lead_hours": [0, 0, 3],
            "in_band": [0.5, 0.25, 1.0],
        }
    )
    option = skill_chart_option(scores, "in_band", title="", percent=True)
    assert option["xAxis"]["data"] == ["0-3", "3-6"]
    by_name = {s["name"]: s["data"] for s in option["series"]}
    assert by_name == {"Kp": [50.0, None], "Hp30": [25.0, 100.0]}


def test_refresh_kp_history_refetches_only_when_stale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[datetime] = []

    def fetch(index: str, start: datetime, end: datetime) -> pl.DataFrame:
        assert index == "Kp"
        assert end > start
        calls.append(start)
        return pl.DataFrame(
            {"time": [T0], "value": [float(len(calls))]},
            schema={"time": pl.Datetime("us", "UTC"), "value": pl.Float64},
        )

    monkeypatch.setattr(source_step_3_pipeline, "fetch_history", fetch)
    path = tmp_path / source_step_3_pipeline.KP_HISTORY_FILENAME
    source_step_3_pipeline.refresh_kp_history(tmp_path)
    source_step_3_pipeline.refresh_kp_history(tmp_path)  # fresh: not refetched
    assert calls == [source_step_3_pipeline.KP_HISTORY_START]

    old = (
        path.stat().st_mtime - source_step_3_pipeline.KP_HISTORY_REFRESH.total_seconds()
    )
    os.utime(path, (old, old))
    source_step_3_pipeline.refresh_kp_history(tmp_path)
    assert pl.read_parquet(path)["value"].to_list() == [2.0]

    def fail(*_: object) -> pl.DataFrame:
        raise ValueError

    monkeypatch.setattr(source_step_3_pipeline, "fetch_history", fail)
    os.utime(path, (old, old))
    source_step_3_pipeline.refresh_kp_history(tmp_path)  # failed: old file kept
    assert pl.read_parquet(path)["value"].to_list() == [2.0]
