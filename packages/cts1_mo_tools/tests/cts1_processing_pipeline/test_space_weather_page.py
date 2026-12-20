"""Tests for the Space Weather page's parsing of GFZ's formats (offline)."""

from datetime import UTC, datetime

from cts1_mo_tools.cts1_processing_pipeline.web_ui.space_weather_page import (
    index_chart_option,
    parse_forecast,
    parse_history,
)

_FORECAST_COLUMNS = "Time (UTC),minimum,0.25-quantile,median,0.75-quantile,maximum"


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


def test_chart_with_only_forecast() -> None:
    forecast = parse_forecast(f"{_FORECAST_COLUMNS}\n20-12-2026 03:00,1,2,3,4,5\n")
    option = index_chart_option("Hp30", None, forecast)
    spread = next(s for s in option["series"] if s["name"] == "forecast range")
    assert spread["data"][0][1] == 4.0  # max - min, stacked on the minimum
