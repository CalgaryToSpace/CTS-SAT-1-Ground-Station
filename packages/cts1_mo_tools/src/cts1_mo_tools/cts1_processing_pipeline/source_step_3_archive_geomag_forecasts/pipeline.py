"""Source step 3: archive GFZ's geomagnetic forecasts.

GFZ Potsdam (CC BY 4.0) publishes an ensemble forecast of Kp, Hp30 and Hp60
for the next 3 days, each new run replacing the last. This step keeps every
run: on each daemon run it fetches the three files and appends any run that
differs from the last one archived for its index. `score_forecasts` then
compares the archived forecasts with what was observed, for the Space Weather
page. Like the other source steps, it doesn't depend on any other step.

It also keeps the observed Kp since before launch (`kp_history.parquet`,
refetched whole at most every `KP_HISTORY_REFRESH`, so GFZ's provisional
values get replaced by its definitive ones), which are joined onto every
downlinked file by its timestamp.

A failed fetch skips that index (or keeps the previous Kp history) and only
logs a warning.
"""

from __future__ import annotations

__all__ = [
    "ARCHIVE_SCHEMA",
    "FORECAST_URLS",
    "INDICES",
    "KP_HISTORY_FILENAME",
    "LEAD_BIN_HOURS",
    "OUTPUT_FILENAME",
    "fetch_forecast",
    "fetch_history",
    "parse_forecast",
    "parse_history",
    "refresh_kp_history",
    "run",
    "score_forecasts",
]

import io
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final

import orjson
import polars as pl
import requests
from loguru import logger

from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history import (
    pipeline as source_step_1_pipeline,
)
from cts1_mo_tools.plural import plural

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_DATA_DIR = source_step_1_pipeline.DEFAULT_DATA_DIR
OUTPUT_FILENAME: Final = "geomag_forecasts.parquet"
KP_HISTORY_FILENAME: Final = "kp_history.parquet"
# A month before launch (2026-05-03), for files stamped by a clock running
# behind (it was 32 days behind in May 2026).
KP_HISTORY_START: Final = datetime(2026, 4, 1, tzinfo=UTC)
KP_HISTORY_REFRESH: Final = timedelta(hours=3)  # Kp's own resolution

INDICES: Final = ("Kp", "Hp30", "Hp60")
_HISTORY_URL: Final = "https://kp.gfz.de/app/json/"
# Kp's forecast isn't published as JSON, so it's the CSV.
FORECAST_URLS: Final = {
    "Kp": "https://spaceweather.gfz.de/fileadmin/Kp-Forecast/CSV/kp_product_file_FORECAST_PAGER_SWIFT_LAST.csv",
    "Hp30": "https://spaceweather.gfz.de/fileadmin/SW-Monitor/hp30_product_file_FORECAST_HP30_SWIFT_DRIVEN_LAST.json",
    "Hp60": "https://spaceweather.gfz.de/fileadmin/SW-Monitor/hp60_product_file_FORECAST_HP60_SWIFT_DRIVEN_LAST.json",
}
_TIMEOUT_SEC: Final = 20
# Scores are grouped by lead time in bins this wide (Kp's own resolution).
LEAD_BIN_HOURS: Final = 3

_FORECAST_COLUMNS: Final = ("minimum", "median", "maximum")
# One row per forecast time per archived run.
ARCHIVE_SCHEMA: Final = {
    "index": pl.String,
    # When this run was first fetched -- GFZ's files carry no issue time, so
    # this stands in for it (late by up to one daemon interval).
    "fetched_at": pl.Datetime("us", "UTC"),
    "time": pl.Datetime("us", "UTC"),  # start of the forecast interval
    "minimum": pl.Float64,
    "median": pl.Float64,
    "maximum": pl.Float64,
}


def parse_history(payload: dict[str, Any], index: str) -> pl.DataFrame:
    """A `kp.gfz.de/app/json` response -> `time` (UTC, interval start),
    `value`."""
    return pl.DataFrame(
        {"time": payload["datetime"], "value": payload[index]},
        schema={"time": pl.String, "value": pl.Float64},
    ).with_columns(
        pl.col("time").str.to_datetime(
            "%Y-%m-%dT%H:%M:%SZ", time_unit="us", time_zone="UTC"
        )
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
        .str.to_datetime("%d-%m-%Y %H:%M", time_unit="us", time_zone="UTC")
        .alias("time"),
        *(pl.col(c).cast(pl.Float64) for c in _FORECAST_COLUMNS),
    )


def _get(url: str, **params: str) -> requests.Response:
    response = requests.get(url, params=params, timeout=_TIMEOUT_SEC)
    response.raise_for_status()
    return response


def fetch_history(index: str, start: datetime, end: datetime) -> pl.DataFrame:
    """Observed `index` from `start` to `end`. Blocking, needs the network."""
    payload = _get(
        _HISTORY_URL,
        start=f"{start:%Y-%m-%dT%H:%M:%SZ}",
        end=f"{end:%Y-%m-%dT%H:%M:%SZ}",
        index=index,
    ).json()
    return parse_history(payload, index)


def fetch_forecast(index: str) -> pl.DataFrame:
    """GFZ's latest forecast run of `index`. Blocking, needs the network."""
    return parse_forecast(_get(FORECAST_URLS[index]).text)


def _latest_run(archive: pl.DataFrame, index: str) -> pl.DataFrame:
    rows = archive.filter(pl.col("index") == index)
    if rows.is_empty():
        return rows
    return rows.filter(pl.col("fetched_at") == pl.col("fetched_at").max()).select(
        "time", *_FORECAST_COLUMNS
    )


def refresh_kp_history(data_dir: Path) -> None:
    """Refetch `kp_history.parquet` (`time`, `value`) in `data_dir` from
    `KP_HISTORY_START`, unless it's younger than `KP_HISTORY_REFRESH`."""
    path = data_dir / KP_HISTORY_FILENAME
    if path.exists() and time.time() - path.stat().st_mtime < (
        KP_HISTORY_REFRESH.total_seconds()
    ):
        return
    try:
        history = fetch_history("Kp", KP_HISTORY_START, datetime.now(UTC))
    except Exception as e:  # noqa: BLE001 -- any failure: keep the old file.
        logger.warning(f"Couldn't fetch the Kp history ({e!r}).")
        return
    tmp_path = path.with_suffix(".tmp")
    history.write_parquet(tmp_path)
    tmp_path.replace(path)
    logger.info(f"{plural(history.height, 'Kp value')} written to {path}.")


def run(*, data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Refresh the Kp history (`refresh_kp_history`), and append each
    index's latest forecast run to `geomag_forecasts.parquet` in
    `data_dir`, unless it's the same as the last one archived."""
    refresh_kp_history(data_dir)
    out_path = data_dir / OUTPUT_FILENAME
    # A file that exists but won't read raises here, rather than being
    # overwritten with only the new runs.
    archive = (
        pl.read_parquet(out_path)
        if out_path.exists()
        else pl.DataFrame(schema=ARCHIVE_SCHEMA)
    )
    now = datetime.now(UTC)
    new_runs: list[pl.DataFrame] = []
    for index in INDICES:
        try:
            forecast = fetch_forecast(index)
        except Exception as e:  # noqa: BLE001 -- any failure: skip this index.
            logger.warning(f"Couldn't fetch the {index} forecast ({e!r}).")
            continue
        if forecast.equals(_latest_run(archive, index)):
            continue
        new_runs.append(
            forecast.select(
                index=pl.lit(index),
                fetched_at=pl.lit(now, dtype=ARCHIVE_SCHEMA["fetched_at"]),
                time="time",
                minimum="minimum",
                median="median",
                maximum="maximum",
            )
        )
    if not new_runs:
        logger.info("No new geomagnetic forecast runs.")
        return

    # shortcut: rewrites the whole file per new run (~20k rows a day); move
    # to day partitions (see `partitions.py`) once that gets slow.
    tmp_path = out_path.with_suffix(".tmp")
    pl.concat([archive, *new_runs]).write_parquet(tmp_path)
    tmp_path.replace(out_path)
    logger.info(
        f"Done. {plural(len(new_runs), 'new forecast run')} archived to {out_path}."
    )


def score_forecasts(archive: pl.DataFrame, observed: pl.DataFrame) -> pl.DataFrame:
    """How good the archived forecasts were, by index and lead time.

    `observed` has `index`, `time` and `value`. Forecasts of an interval that
    had begun before the run was fetched (negative lead) are left out. One
    row per (`index`, `lead_hours`: the start of a `LEAD_BIN_HOURS`-wide lead
    time bin): `points` scored, `runs` they came from, `mae` and `bias`
    (mean median minus observed) of the median forecast, and `in_band`, the
    share of observed values within the ensemble's min-max range.
    """
    bin_us = LEAD_BIN_HOURS * 3_600_000_000
    return (
        archive.join(observed, on=["index", "time"])
        .with_columns(
            lead_us=(pl.col("time") - pl.col("fetched_at")).dt.total_microseconds()
        )
        .filter(pl.col("lead_us") >= 0)
        .group_by(
            "index",
            lead_hours=(pl.col("lead_us") // bin_us * LEAD_BIN_HOURS).cast(pl.Int64),
        )
        .agg(
            points=pl.len(),
            runs=pl.col("fetched_at").n_unique(),
            mae=(pl.col("median") - pl.col("value")).abs().mean(),
            bias=(pl.col("median") - pl.col("value")).mean(),
            in_band=pl.col("value")
            .is_between(pl.col("minimum"), pl.col("maximum"))
            .mean(),
        )
        .sort("index", "lead_hours")
    )
