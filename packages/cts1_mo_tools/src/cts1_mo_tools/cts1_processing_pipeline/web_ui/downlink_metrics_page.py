"""The "Downlink Metrics" page: how much is coming down from the satellite -- files
completed, their size, and packets received -- this week against last week and
the best week, and per day or week over the mission. Weeks start on Monday, UTC.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = [
    "DOWNLINK_METRICS_PATH",
    "METRICS",
    "build_downlink_metrics_page",
    "hourly_totals",
    "totals_per_period",
    "week_comparison",
]

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final

import polars as pl
from nicegui import ui

from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)

from .data import load_packet_counts_per_window
from .downlinked_files import load_downlinked_files
from .layout import page_shell

if TYPE_CHECKING:
    from pathlib import Path

DOWNLINK_METRICS_PATH: Final = "/downlink-metrics"

METRICS: Final = {
    "files": "Files completed",
    "megabytes": "MB completed",
    "packets": "Packets received (all types)",
}
"""Column of `hourly_totals` -> its label."""

_PERIODS: Final = {"1d": "Daily", "1w": "Weekly"}
_BAR_COLOR: Final = "#5B8FF9"


def hourly_totals(packet_counts: pl.DataFrame, files: pl.DataFrame) -> pl.DataFrame:
    """`time` (the hour's start) and each of `METRICS`, for every hour with any.

    `packet_counts` is `data.load_packet_counts_per_window`'s output, hourly;
    `files` is `downlinked_files.load_downlinked_files`'.
    """
    packets = packet_counts.select(
        time="window_start", packets=pl.col("count").cast(pl.Int64)
    )
    if files.is_empty():
        completed = pl.DataFrame(schema={"time": packets.schema["time"]})
    else:
        completed = files.drop_nulls("completed_at").select(
            time=pl.col("completed_at").dt.truncate("1h"),
            files=pl.lit(1, pl.Int64),
            megabytes=pl.col("byte_length") / 1e6,
        )
    return (
        pl.concat(
            [
                pl.DataFrame(schema={"files": pl.Int64, "megabytes": pl.Float64}),
                packets,
                completed,
            ],
            how="diagonal",
        )
        .group_by("time")
        .agg(pl.col(*METRICS).sum())
        .sort("time")
    )


def totals_per_period(totals: pl.DataFrame, period: str, now: datetime) -> pl.DataFrame:
    """`totals` per `period` ("1d" or "1w"), up to the one `now` is in, with
    zeros where nothing came down."""
    if totals.is_empty():
        return totals
    per_period = totals.group_by(pl.col("time").dt.truncate(period)).agg(
        pl.col(*METRICS).sum()
    )
    periods = pl.select(
        time=pl.datetime_range(
            per_period["time"].sort()[0],
            pl.lit(now, pl.Datetime("us", "UTC")),
            period,
        )
    )
    return periods.join(per_period, on="time", how="left").fill_null(0).sort("time")


@dataclass(frozen=True, slots=True)
class WeekComparison:
    this_week: float
    last_week_by_now: float
    """Last week's total by this time of the week (to the hour)."""
    best_week: float
    best_week_start: datetime


def week_comparison(
    totals: pl.DataFrame, metric: str, now: datetime
) -> WeekComparison | None:
    """This week's `metric` so far, against others'; None with no data."""
    weeks = totals_per_period(totals, "1w", now)
    if weeks.is_empty():
        return None
    week_start = weeks["time"][-1]
    week = timedelta(weeks=1)
    best = weeks.sort(metric, descending=True, maintain_order=True).row(0, named=True)
    return WeekComparison(
        this_week=weeks[metric][-1],
        last_week_by_now=float(
            totals.filter(
                pl.col("time") >= week_start - week, pl.col("time") <= now - week
            )[metric].sum()
        ),
        best_week=best[metric],
        best_week_start=best["time"],
    )


def _number(metric: str, value: float) -> str:
    return f"{value:,.2f}" if metric == "megabytes" else f"{value:,.0f}"


def _card(metric: str, week: WeekComparison) -> None:
    with ui.card().classes("grow gap-1"):
        ui.label(f"{METRICS[metric]} this week").classes("text-caption text-grey")
        ui.label(_number(metric, week.this_week)).classes("text-3xl font-bold")
        change = ""
        if week.last_week_by_now:
            change = f" ({week.this_week / week.last_week_by_now - 1:+.0%})"
        ui.label(
            f"{_number(metric, week.last_week_by_now)} by this time last week{change}"
        )
        if week.best_week and week.this_week == week.best_week:
            ui.label("Best week yet!").classes("font-medium text-positive")
        else:
            ui.label(
                f"Best week: {_number(metric, week.best_week)} "
                f"({week.best_week_start:%Y-%m-%d})"
            )


def _chart_option(per_period: pl.DataFrame, metric: str) -> dict[str, Any]:
    """ECharts bars of `metric`, the last (still under way) one faded."""
    values = [round(v, 3) for v in per_period[metric].to_list()]
    return {
        "animation": False,
        "title": {"text": METRICS[metric], "textStyle": {"fontSize": 14}},
        "grid": {"left": 60, "right": 20, "top": 40, "bottom": 30},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "xAxis": {
            "type": "category",
            "data": per_period["time"].dt.strftime("%Y-%m-%d").to_list(),
        },
        "yAxis": {"type": "value"},
        "dataZoom": [{"type": "inside"}],
        "series": [
            {
                "name": METRICS[metric],
                "type": "bar",
                "color": _BAR_COLOR,
                "barMaxWidth": 24,
                "itemStyle": {"borderRadius": [4, 4, 0, 0]},
                "data": [
                    *values[:-1],
                    {"value": values[-1], "itemStyle": {"opacity": 0.5}},
                ],
            }
        ],
    }


def build_downlink_metrics_page(data_dir: Path) -> None:
    """Render the Downlink Metrics page's content into the current NiceGUI context."""
    now = datetime.now(UTC)
    files = load_downlinked_files(data_dir)
    totals = hourly_totals(
        load_packet_counts_per_window(
            data_dir / step_3_pipeline.OUTPUT_FILENAME, every=timedelta(hours=1)
        ),
        files,
    )
    with page_shell():
        ui.label("Downlink Metrics").classes("text-lg font-bold")
        if totals.is_empty():
            ui.label("Nothing received yet.").classes("text-grey")
            return
        if files.height and files["is_complete"].any() and not totals["files"].sum():
            ui.label(
                "Files' completion times will show once the pipeline next runs."
            ).classes("text-warning")

        with ui.row().classes("w-full gap-4"):
            for metric in METRICS:
                if week := week_comparison(totals, metric, now):
                    _card(metric, week)
        ui.label(
            "Whole mission: "
            + ", ".join(
                f"{_number(metric, float(totals[metric].sum()))} {label}"
                for metric, label in (
                    ("files", "files"),
                    ("megabytes", "MB"),
                    ("packets", "packets"),
                )
            )
            + f" since {totals['time'][0]:%Y-%m-%d}."
        ).classes("font-medium")

        @ui.refreshable
        def charts() -> None:
            per_period = totals_per_period(totals, period.value, now)
            for metric in METRICS:
                ui.echart(_chart_option(per_period, metric)).classes("w-full h-64")

        period = ui.toggle(_PERIODS, value="1w", on_change=charts.refresh)
        ui.label(
            "Days and weeks (from Monday) are in UTC; the faded bar is still under "
            "way. A file counts once, when its last missing piece arrived. Packets "
            "are distinct ones of every type (beacons, telecommand responses, file "
            "downlinks, ...), and also depend on how many stations are listening."
        ).classes("text-caption text-grey")
        charts()
