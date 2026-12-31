from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import polars as pl
from cts1_mo_tools.cts1_decode_satnogs_packets import PACKET_TYPE_ENUM
from cts1_mo_tools.cts1_processing_pipeline.web_ui.charts import (
    ChartSpec,
    chart_option,
    packet_counts_histogram_option,
)

_BASE = datetime(2026, 11, 1, tzinfo=UTC)


def _beacons(values: Sequence[object]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "utc_time": [_BASE + timedelta(seconds=10 * i) for i in range(len(values))],
            "x": values,
        }
    ).with_columns(pl.col("utc_time").cast(pl.Datetime("us", "UTC")))


def test_series_is_sent_as_epoch_ms() -> None:
    option = chart_option(ChartSpec("X", ["x"]), _beacons([1.0, 2.0, 3.0]))
    assert option is not None
    data = option["series"][0]["data"]
    base_ms = int(_BASE.timestamp() * 1000)
    assert data == [[base_ms, 1.0], [base_ms + 10_000, 2.0], [base_ms + 20_000, 3.0]]


def test_packet_type_colors_do_not_depend_on_types_present() -> None:
    def colors(types: list[str | None]) -> dict[str | None, str]:
        counts = pl.DataFrame(
            {
                "window_start": [_BASE] * len(types),
                "packet_type": pl.Series(types, dtype=PACKET_TYPE_ENUM),
                "count": [1] * len(types),
            }
        )
        option = packet_counts_histogram_option(counts, title="")
        assert option is not None
        return {s["name"]: s["color"] for s in option["series"]}

    every = colors([None, *PACKET_TYPE_ENUM.categories])
    assert len(set(every.values())) == len(every)
    for packet_type, color in every.items():
        assert colors([packet_type]) == {packet_type: color}
