"""The "Space Weather" page: recent history and the ensemble forecast of the
geomagnetic indices Kp (3-hourly), Hp30 and Hp60 (half-hourly, hourly), all
from GFZ Potsdam (CC BY 4.0): history from `kp.gfz.de`'s JSON API, forecasts
from GFZ's SWIFT-driven forecast products, both fetched when the page loads.
Above them, the Moon's phase now and over the coming days (computed here).
Below them, how good past forecasts were: source step 3's archive of every
forecast run, scored against what was then observed.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = [
    "SPACE_WEATHER_PATH",
    "build_space_weather_page",
    "index_chart_option",
    "skill_chart_option",
]

import asyncio
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path  # noqa: TC003 -- tyro needs this at runtime elsewhere
from typing import Any, Final

import polars as pl
import requests
from cachetools import TTLCache, cached
from loguru import logger
from nicegui import run, ui

from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.source_step_3_archive_geomag_forecasts import (  # noqa: E501
    pipeline as source_step_3_pipeline,
)

from .layout import page_shell

SPACE_WEATHER_PATH: Final = "/space-weather"

INDICES: Final = source_step_3_pipeline.INDICES
HISTORY_DAYS: Final = 7
MOON_DAYS: Final = 7  # Moon phases shown ahead.
_FORECAST_INFO_URL: Final = "https://spaceweather.gfz.de/products-data/observatory-based-geomagnetic-forecasts/forecasting-global-kp-and-hpo-indices"
# Shown above each index's chart.
_INDEX_EXPLANATIONS: Final = {
    "Kp": (
        "Kp: the planetary geomagnetic activity index, one value per 3 hours,"
        " from 13 mid-latitude observatories. Quasi-logarithmic scale from 0"
        " (quiet) to 9 (extreme storm), in thirds; capped at 9. The long-standing"
        " standard (since 1932), but too coarse to resolve short disturbances."
    ),
    "Hp30": (
        "Hp30: Kp's half-hourly sibling (the Hpo family), from the same"
        " observatories and on the same scale, but with no upper limit."
        " The quickest to show a substorm, and the noisiest."
    ),
    "Hp60": (
        "Hp60: as Hp30, but hourly -- between Hp30 and Kp in time resolution,"
        " so it smooths Hp30's spikes while still catching events a 3-hour Kp"
        " averages away. Also has no upper limit."
    ),
}
# GFZ republishes these every half hour at most.
_CACHE_TTL_SECONDS: Final = 15 * 60
_FETCH_ERRORS: Final = (
    requests.RequestException,
    ValueError,
    KeyError,
    pl.exceptions.PolarsError,
)

_HISTORY_COLOR: Final = "#5B8FF9"
_FORECAST_COLOR: Final = "#E8684A"
_INDEX_COLORS: Final = {"Kp": "#5B8FF9", "Hp30": "#5AD8A6", "Hp60": "#F6BD16"}
# Kp (and Hpo, on the same scale) >= 5 is a geomagnetic storm (NOAA G1).
_STORM_LEVEL: Final = 5
_JS_TOOLTIP_TIME: Final = (
    "new Date(ps[0].value[0]).toISOString().slice(0, 16).replace('T', ' ')"
)

_Loaded = tuple[pl.DataFrame | None, pl.DataFrame | None]


@cached(TTLCache(maxsize=len(INDICES), ttl=_CACHE_TTL_SECONDS), lock=threading.Lock())
def _load_index(index: str) -> _Loaded:
    """(history, forecast) for `index`; either is None if its fetch failed."""
    now = datetime.now(UTC)
    history = forecast = None
    try:
        history = source_step_3_pipeline.fetch_history(
            index, now - timedelta(days=HISTORY_DAYS), now
        )
    except _FETCH_ERRORS:
        logger.exception(f"Fetching {index} history failed")
    try:
        forecast = source_step_3_pipeline.fetch_forecast(index)
    except _FETCH_ERRORS:
        logger.exception(f"Fetching {index} forecast failed")
    return history, forecast


@dataclass(frozen=True, slots=True)
class _Skill:
    scores: pl.DataFrame  # as `score_forecasts` returns
    runs: int  # forecast runs archived, all indices together
    since: datetime  # the first one's fetch
    unobserved: tuple[str, ...]  # indices whose observed values didn't fetch


@cached(TTLCache(maxsize=2, ttl=_CACHE_TTL_SECONDS), lock=threading.Lock())
def _load_skill(data_dir: Path) -> _Skill | None:
    """Source step 3's archive scored against observed values; None if there's
    nothing archived yet."""
    path = data_dir / source_step_3_pipeline.OUTPUT_FILENAME
    if not path.exists():
        return None
    archive = pl.read_parquet(path)
    if archive.is_empty():
        return None
    now = datetime.now(UTC)
    observed: list[pl.DataFrame] = []
    unobserved: list[str] = []
    for index in INDICES:
        start = archive.filter(pl.col("index") == index)["time"].min()
        if not isinstance(start, datetime) or start > now:
            continue
        try:
            history = source_step_3_pipeline.fetch_history(index, start, now)
        except _FETCH_ERRORS:
            logger.exception(f"Fetching {index} history for scoring failed")
            unobserved.append(index)
            continue
        observed.append(history.with_columns(index=pl.lit(index)))
    observed_df = (
        pl.concat(observed)
        if observed
        else archive.clear().select("index", "time", value="median")
    )
    since = archive["fetched_at"].min()
    assert isinstance(since, datetime)
    return _Skill(
        scores=source_step_3_pipeline.score_forecasts(archive, observed_df),
        runs=archive.select("index", "fetched_at").n_unique(),
        since=since,
        unobserved=tuple(unobserved),
    )


def _points(df: pl.DataFrame, column: str) -> list[tuple[Any, ...]]:
    """[[epoch ms, value], ...] -- what ECharts' time axis takes."""
    return df.select(pl.col("time").dt.epoch("ms"), column).rows()


def index_chart_option(
    index: str, history: pl.DataFrame | None, forecast: pl.DataFrame | None
) -> dict[str, Any]:
    """ECharts option: `history` as a step line, `forecast`'s median dashed
    over its ensemble's min-max band, and a "now" marker."""
    series: list[dict[str, Any]] = []
    if history is not None:
        series.append(
            {
                "name": f"{index} (observed)",
                "type": "line",
                "step": "start",
                "showSymbol": False,
                "color": _HISTORY_COLOR,
                "data": _points(history, "value"),
                "markLine": {
                    "symbol": "none",
                    "silent": True,
                    "label": {"formatter": "now"},
                    "lineStyle": {"color": "#888"},
                    "data": [{"xAxis": int(datetime.now(UTC).timestamp() * 1000)}],
                },
                # Storm level and up.
                "markArea": {
                    "silent": True,
                    "itemStyle": {"color": "rgba(232, 104, 74, 0.08)"},
                    "data": [[{"yAxis": _STORM_LEVEL}, {"yAxis": 9}]],
                },
            }
        )
    if forecast is not None:
        # The band: an invisible line at the minimum, and the max-min spread
        # stacked on it and filled.
        band = forecast.with_columns(spread=pl.col("maximum") - pl.col("minimum"))
        series += [
            {
                "name": "forecast min",
                "type": "line",
                "stack": "band",
                "showSymbol": False,
                "lineStyle": {"opacity": 0},
                "tooltip": {"show": False},
                "data": _points(band, "minimum"),
            },
            {
                "name": "forecast range",
                "type": "line",
                "stack": "band",
                "showSymbol": False,
                "lineStyle": {"opacity": 0},
                "areaStyle": {"color": _FORECAST_COLOR, "opacity": 0.2},
                "tooltip": {"show": False},
                "data": _points(band, "spread"),
            },
            {
                "name": f"{index} (forecast median)",
                "type": "line",
                "showSymbol": False,
                "color": _FORECAST_COLOR,
                "lineStyle": {"type": "dashed"},
                "data": _points(forecast, "median"),
            },
        ]
    return {
        "animation": False,
        "useUTC": True,
        "title": {"text": index, "textStyle": {"fontSize": 14}},
        "grid": {"left": 40, "right": 20, "top": 40, "bottom": 30},
        "legend": {
            "top": 0,
            "right": 0,
            "data": [f"{index} (observed)", f"{index} (forecast median)"],
        },
        "tooltip": {
            "trigger": "axis",
            ":formatter": (
                f"ps => {_JS_TOOLTIP_TIME} + ' UTC' + ps.map(p => '<br>' + p.marker"
                " + p.seriesName + ': ' + (p.value[1] ?? NaN).toFixed(2)).join('')"
            ),
        },
        "xAxis": {"type": "time"},
        # Hp30/Hp60 have no upper limit, unlike Kp: let them pass 9.
        "yAxis": {
            "type": "value",
            "min": 0,
            ":max": "v => Math.max(9, Math.ceil(v.max))",
            "interval": 1,
        },
        "dataZoom": [{"type": "inside"}],
        "series": series,
    }


def skill_chart_option(
    scores: pl.DataFrame, column: str, *, title: str, percent: bool = False
) -> dict[str, Any]:
    """ECharts option: `scores[column]` by lead time, one line per index."""
    leads = scores["lead_hours"].unique().sort().to_list()
    scale = 100 if percent else 1
    series = []
    for index in INDICES:
        rows = dict(
            scores.filter(pl.col("index") == index)
            .select("lead_hours", column)
            .iter_rows()
        )
        if not rows:
            continue
        series.append(
            {
                "name": index,
                "type": "line",
                "color": _INDEX_COLORS[index],
                "connectNulls": False,
                "data": [
                    None if rows.get(lead) is None else rows[lead] * scale
                    for lead in leads
                ],
            }
        )
    unit = "%" if percent else ""
    return {
        "animation": False,
        "title": {"text": title, "textStyle": {"fontSize": 14}},
        "grid": {"left": 50, "right": 20, "top": 40, "bottom": 40},
        "legend": {"top": 0, "right": 0},
        "tooltip": {
            "trigger": "axis",
            ":valueFormatter": f"v => v == null ? '-' : v.toFixed(2) + '{unit}'",
        },
        "xAxis": {
            "type": "category",
            "name": "Hours ahead",
            "nameLocation": "middle",
            "nameGap": 25,
            "data": [
                f"{lead}-{lead + source_step_3_pipeline.LEAD_BIN_HOURS}"
                for lead in leads
            ],
        },
        "yAxis": {"type": "value", "min": 0, **({"max": 100} if percent else {})},
        "series": series,
    }


def _index_charts(data: dict[str, _Loaded]) -> None:
    for index, (history, forecast) in data.items():
        ui.label(_INDEX_EXPLANATIONS[index]).classes("text-caption")
        if history is None and forecast is None:
            ui.label(f"Couldn't fetch {index} from GFZ.").classes("text-negative")
            continue
        if history is None or forecast is None:
            missing = "history" if history is None else "forecast"
            ui.label(f"Couldn't fetch the {index} {missing}.").classes(
                "text-caption text-negative"
            )
        ui.echart(index_chart_option(index, history, forecast)).classes("w-full h-80")


def _moon_section() -> None:
    """The Moon's phase now, and at this time on each of the coming days."""
    now = datetime.now(UTC)
    phase, lit = orbit.moon_phase(now)
    ui.label("Moon").classes("text-lg font-bold")
    ui.label(f"Now: {phase}, {lit:.0%} lit").classes("font-medium").tooltip(
        "The share of its disc that's sunlit. Moonlight falls off faster than "
        "that: a half Moon is only about a tenth as bright as a full one."
    )
    with ui.row().classes("gap-x-4 gap-y-2"):
        for days in range(1, MOON_DAYS + 1):
            day = now + timedelta(days=days)
            phase, lit = orbit.moon_phase(day)
            with ui.column().classes("items-center gap-0 text-caption"):
                ui.label(f"{day:%a %b %d}").classes("text-grey")
                ui.label(f"{phase.split()[0]} {lit:.0%}").tooltip(phase)


def _skill_section(skill: _Skill | None) -> None:
    ui.label("Forecast Skill").classes("text-lg font-bold mt-4")
    if skill is None or skill.scores.is_empty():
        ui.label(
            "Nothing to score yet: source step 3 of the pipeline archives each new GFZ"
            " forecast run, and scores appear here once their forecast times have"
            " passed."
            + (f" {skill.runs} runs archived so far." if skill is not None else "")
        ).classes("text-caption")
        return
    ui.label(
        f"{skill.runs} forecast runs archived since {skill.since:%Y-%m-%d %H:%M} UTC,"
        " each scored against what was then observed, by how far ahead it was"
        f" made ({source_step_3_pipeline.LEAD_BIN_HOURS}-hour bins). Bias above 0 means"
        " the median forecast ran high. Until weeks of runs build up, the longer"
        " leads rest on few points."
    ).classes("text-caption")
    if skill.unobserved:
        ui.label(
            f"Couldn't fetch observed {', '.join(skill.unobserved)} to score them."
        ).classes("text-caption text-negative")
    with ui.grid(columns="repeat(auto-fit, minmax(28rem, 1fr))").classes("w-full"):
        for column, title, percent in (
            ("mae", "Mean Absolute Error of the Median", False),
            ("bias", "Bias of the Median", False),
            ("in_band", "Observed Within the Min-Max Range", True),
        ):
            option = skill_chart_option(
                skill.scores, column, title=title, percent=percent
            )
            if column == "bias":
                option["yAxis"].pop("min")  # bias can be negative
            ui.echart(option).classes("w-full h-72")


def build_space_weather_page(data_dir: Path) -> None:
    """Build the page: one chart per index, then the archived forecasts'
    scores, each filled in once its data's loaded."""

    @ui.refreshable
    def charts(data: dict[str, _Loaded]) -> None:
        if data:
            _index_charts(data)
        else:
            ui.spinner(size="lg")

    @ui.refreshable
    def skill_content(state: dict[str, _Skill | None]) -> None:
        if "skill" not in state:
            ui.spinner(size="lg")
        elif "error" in state:
            ui.label("Forecast Skill").classes("text-lg font-bold mt-4")
            ui.label("Couldn't read source step 3's forecast archive.").classes(
                "text-negative"
            )
        else:
            _skill_section(state["skill"])

    async def _load_charts() -> None:
        loaded = await asyncio.gather(
            *(run.io_bound(_load_index, index) for index in INDICES)
        )
        charts.refresh(dict(zip(INDICES, loaded, strict=True)))

    async def _load_skill_content() -> None:
        try:
            skill = await run.io_bound(_load_skill, data_dir)
        except (OSError, pl.exceptions.PolarsError):
            logger.exception("Reading the forecast archive failed")
            skill_content.refresh({"skill": None, "error": None})
            return
        skill_content.refresh({"skill": skill})

    async def _load() -> None:
        await asyncio.gather(_load_charts(), _load_skill_content())

    with page_shell():
        ui.label("Space Weather").classes("text-2xl font-bold")
        _moon_section()
        ui.label("Geomagnetic Activity").classes("text-lg font-bold mt-4")
        with ui.row().classes("text-caption gap-1 items-baseline"):
            ui.label(
                f"The last {HISTORY_DAYS} days and GFZ's"
                " ensemble forecast (dashed median, shaded min-max). Shaded from"
                " 5 up: storm level (G1+). Data:"
            )
            ui.link("GFZ Potsdam", "https://kp.gfz.de/en/", new_tab=True)
            ui.label(", CC BY 4.0.")
            ui.link(
                "About GFZ's Kp and Hpo forecasts.", _FORECAST_INFO_URL, new_tab=True
            )
        charts({})
        skill_content({})

    ui.timer(0, _load, once=True)
