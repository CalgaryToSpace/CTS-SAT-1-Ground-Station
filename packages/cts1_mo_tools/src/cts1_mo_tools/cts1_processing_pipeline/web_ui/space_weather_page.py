"""The "Space Weather" page: recent history and the ensemble forecast of the
geomagnetic indices Kp (3-hourly), Hp30 and Hp60 (half-hourly, hourly), all
from GFZ Potsdam (CC BY 4.0): history from `kp.gfz.de`'s JSON API, forecasts
from GFZ's SWIFT-driven forecast products. Fetched when the page loads, not
by the pipeline -- nothing here is stored.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = [
    "INDICES",
    "SPACE_WEATHER_PATH",
    "build_space_weather_page",
    "index_chart_option",
    "parse_forecast",
    "parse_history",
]

import asyncio
import io
import threading
from datetime import UTC, datetime, timedelta
from typing import Any, Final

import orjson
import polars as pl
import requests
from cachetools import TTLCache, cached
from loguru import logger
from nicegui import run, ui

from .layout import page_shell

SPACE_WEATHER_PATH: Final = "/space-weather"

INDICES: Final = ("Kp", "Hp30", "Hp60")
HISTORY_DAYS: Final = 7
_HISTORY_URL: Final = "https://kp.gfz.de/app/json/"
# Kp's forecast isn't published as JSON, so it's the CSV.
_FORECAST_URLS: Final = {
    "Kp": "https://spaceweather.gfz.de/fileadmin/Kp-Forecast/CSV/kp_product_file_FORECAST_PAGER_SWIFT_LAST.csv",
    "Hp30": "https://spaceweather.gfz.de/fileadmin/SW-Monitor/hp30_product_file_FORECAST_HP30_SWIFT_DRIVEN_LAST.json",
    "Hp60": "https://spaceweather.gfz.de/fileadmin/SW-Monitor/hp60_product_file_FORECAST_HP60_SWIFT_DRIVEN_LAST.json",
}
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
_TIMEOUT_SEC: Final = 20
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
# Kp (and Hpo, on the same scale) >= 5 is a geomagnetic storm (NOAA G1).
_STORM_LEVEL: Final = 5
_JS_TOOLTIP_TIME: Final = (
    "new Date(ps[0].value[0]).toISOString().slice(0, 16).replace('T', ' ')"
)


def parse_history(payload: dict[str, Any], index: str) -> pl.DataFrame:
    """A `kp.gfz.de/app/json` response -> `time` (UTC), `value`."""
    return pl.DataFrame(
        {
            "time": payload["datetime"],
            "value": payload[index],
        },
        schema={"time": pl.String, "value": pl.Float64},
    ).with_columns(
        pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC")
    )


def parse_forecast(raw: str) -> pl.DataFrame:
    """A GFZ forecast product, as CSV or as pandas-style column JSON
    (`{col: {row: value}}`) -> `time` (UTC), and the ensemble's `minimum`,
    `median` and `maximum`."""
    if raw.lstrip().startswith("{"):
        df = pl.DataFrame(
            {col: list(rows.values()) for col, rows in orjson.loads(raw).items()},
            strict=False,  # JSON numbers mix ints and floats
        )
    else:
        df = pl.read_csv(io.StringIO(raw))
    return df.select(
        pl.col("Time (UTC)")
        .str.to_datetime("%d-%m-%Y %H:%M", time_zone="UTC")
        .alias("time"),
        *(pl.col(c).cast(pl.Float64) for c in ("minimum", "median", "maximum")),
    )


def _get(url: str, **params: str) -> requests.Response:
    response = requests.get(url, params=params, timeout=_TIMEOUT_SEC)
    response.raise_for_status()
    return response


_Loaded = tuple[pl.DataFrame | None, pl.DataFrame | None]


@cached(TTLCache(maxsize=len(INDICES), ttl=_CACHE_TTL_SECONDS), lock=threading.Lock())
def _load_index(index: str) -> _Loaded:
    """(history, forecast) for `index`; either is None if its fetch failed."""
    now = datetime.now(UTC)
    history = forecast = None
    try:
        payload = _get(
            _HISTORY_URL,
            start=f"{now - timedelta(days=HISTORY_DAYS):%Y-%m-%dT%H:%M:%SZ}",
            end=f"{now:%Y-%m-%dT%H:%M:%SZ}",
            index=index,
        ).json()
        history = parse_history(payload, index)
    except _FETCH_ERRORS:
        logger.exception(f"Fetching {index} history failed")
    try:
        forecast = parse_forecast(_get(_FORECAST_URLS[index]).text)
    except _FETCH_ERRORS:
        logger.exception(f"Fetching {index} forecast failed")
    return history, forecast


def _points(df: pl.DataFrame, column: str) -> list[list[Any]]:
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
        # Hp30/Hp60 are open-ended, unlike Kp: let them pass 9.
        "yAxis": {
            "type": "value",
            "min": 0,
            ":max": "v => Math.max(9, Math.ceil(v.max))",
            "interval": 1,
        },
        "dataZoom": [{"type": "inside"}],
        "series": series,
    }


def build_space_weather_page() -> None:
    """Build the page: one chart per index, filled in once GFZ answers."""

    @ui.refreshable
    def charts(data: dict[str, _Loaded]) -> None:
        if not data:
            ui.spinner(size="lg")
            return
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
            ui.echart(index_chart_option(index, history, forecast)).classes(
                "w-full h-80"
            )

    async def _reload() -> None:
        loaded = await asyncio.gather(
            *(run.io_bound(_load_index, index) for index in INDICES)
        )
        charts.refresh(dict(zip(INDICES, loaded, strict=True)))

    with page_shell():
        ui.label("Space Weather").classes("text-2xl font-bold")
        with ui.row().classes("text-caption gap-1 items-baseline"):
            ui.label(
                f"Geomagnetic activity, last {HISTORY_DAYS} days and GFZ's"
                " ensemble forecast (dashed median, shaded min-max). Shaded from"
                " 5 up: storm level (G1+). Data:"
            )
            ui.link("GFZ Potsdam", "https://kp.gfz.de/en/", new_tab=True)
            ui.label(", CC BY 4.0.")
            ui.link(
                "About GFZ's Kp and Hpo forecasts.", _FORECAST_INFO_URL, new_tab=True
            )
        charts({})

    ui.timer(0, _reload, once=True)
