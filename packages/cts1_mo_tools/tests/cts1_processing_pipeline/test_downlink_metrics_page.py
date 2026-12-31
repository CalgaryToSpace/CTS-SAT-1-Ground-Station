from datetime import UTC, datetime, timedelta

import polars as pl
from cts1_mo_tools.cts1_decode_satnogs_packets import PACKET_TYPE_ENUM
from cts1_mo_tools.cts1_processing_pipeline.web_ui.downlink_metrics_page import (
    hourly_totals,
    totals_per_period,
    week_comparison,
)

_MONDAY = datetime(2026, 12, 7, tzinfo=UTC)
_NOW = _MONDAY + timedelta(weeks=2, days=2, hours=12)  # a Wednesday
_UTC = pl.Datetime("us", "UTC")
_COUNTS_SCHEMA = {
    "window_start": _UTC,
    "packet_type": PACKET_TYPE_ENUM,
    "count": pl.UInt32,
}


def _totals(packets: dict[datetime, int], files: dict[datetime, int]) -> pl.DataFrame:
    return hourly_totals(
        pl.DataFrame(
            {
                "window_start": list(packets),
                "packet_type": ["BEACON_BASIC"] * len(packets),
                "count": list(packets.values()),
            },
            schema=_COUNTS_SCHEMA,
        ),
        pl.DataFrame(
            {
                "completed_at": [*files, None],
                "byte_length": [*files.values(), 999],
            },
            schema={"completed_at": _UTC, "byte_length": pl.Int64},
        ),
    )


def test_quiet_periods_are_zero_and_incomplete_files_not_counted() -> None:
    totals = _totals({_MONDAY: 5}, {_MONDAY + timedelta(minutes=90): 2_000_000})
    weeks = totals_per_period(totals, "1w", _NOW)
    assert weeks["time"].to_list() == [_MONDAY + timedelta(weeks=i) for i in range(3)]
    assert weeks["packets"].to_list() == [5, 0, 0]
    assert weeks["files"].to_list() == [1, 0, 0]
    assert weeks["megabytes"].to_list() == [2.0, 0, 0]
    assert totals_per_period(totals, "1d", _NOW).height == 17


def test_week_is_compared_with_last_week_by_the_same_time() -> None:
    last_week = _MONDAY + timedelta(weeks=1)
    totals = _totals(
        {
            _MONDAY: 50,
            last_week: 10,
            last_week + timedelta(days=4): 20,  # after this time of the week
            _MONDAY + timedelta(weeks=2): 15,
        },
        {},
    )
    week = week_comparison(totals, "packets", _NOW)
    assert week is not None
    assert (week.this_week, week.last_week_by_now) == (15, 10)
    assert (week.best_week, week.best_week_start) == (50, _MONDAY)


def test_no_data() -> None:
    totals = _totals({}, {})
    assert totals.is_empty()
    assert week_comparison(totals, "files", _NOW) is None
    counts = pl.DataFrame(schema=_COUNTS_SCHEMA)
    assert hourly_totals(counts, pl.DataFrame()).is_empty()


def test_file_downlink_packets_are_told_apart_from_the_rest() -> None:
    counts = pl.DataFrame(
        {
            "window_start": [_MONDAY] * 3,
            "packet_type": ["BULK_FILE_DOWNLINK", "BEACON_BASIC", None],
            "count": [7, 2, 1],
        },
        schema=_COUNTS_SCHEMA,
    )
    row = hourly_totals(counts, pl.DataFrame()).row(0, named=True)
    assert (row["packets"], row["file_packets"]) == (10, 7)
