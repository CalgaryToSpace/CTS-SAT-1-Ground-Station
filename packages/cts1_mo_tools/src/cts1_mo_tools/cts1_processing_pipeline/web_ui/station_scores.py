"""How likely each SatNOGS station is to hear a packet, by how high the
satellite is in its sky, for planning downlinks (see
`plan_ops.downlink_all_rows`).

Scored on the satellite's basic beacons: each carries a count of those sent
since boot, one every `BEACON_PERIOD_SEC`, so the ones nobody heard are known
too. That scores a station that listens alone as fairly as one of a crowd --
counting the packets other stations heard, as this once did, can't.
"""

from __future__ import annotations

__all__ = [
    "STATION_SCORE_HISTORY",
    "STEP_SEC",
    "StationScores",
    "hearing_chance",
    "station_scores",
]

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl

from cts1_mo_tools import adcs_pointing as pointing
from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history import (
    pipeline as source_step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.source_step_2_fetch_satnogs_schedule import (  # noqa: E501
    pipeline as source_step_2_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)

if TYPE_CHECKING:
    from pathlib import Path

STATION_SCORE_HISTORY: Final = timedelta(days=30)
"""How far back `station_scores` looks: stations change."""

BEACON_PERIOD_SEC: Final = (15, 30)
"""The least and most: about 21 s. Beacon counts further from it than this
aren't of one boot."""

STEP_SEC: Final = 10
"""`hearing_chance`'s time step."""

_BAND_DEG: Final = 10
_BANDS: Final = 7
"""Elevation bands: 0-10 deg, ..., and all of 60-90 deg."""
_PRIOR_BEACONS: Final = 30
"""A station's rate in a band starts from what its other bands suggest, as if
seen over this many beacons."""


@dataclass(frozen=True, slots=True)
class StationScores:
    table: pl.DataFrame
    """A row per station, best first: ground_station, station_name,
    observations, sent and heard (beacons, during its observations), score
    (heard / sent), low and high (its chance under 20 deg, and over 60 deg)."""
    chances: dict[int, np.ndarray]
    """Each station's chance of hearing a packet, by elevation band."""
    average: np.ndarray
    """The same over all stations: for one not scored yet."""


def _positions_m(data_dir: Path, times_sec: np.ndarray) -> np.ndarray:
    """The satellite's Earth-fixed position (m) at each of `times_sec` (Unix)."""
    path = data_dir / source_step_1_pipeline.OUTPUT_FILENAME
    if not path.exists():
        msg = f"No TLE history yet -- run source step 1 (it writes {path.name})."
        raise LookupError(msg)
    tles = pl.read_parquet(path).sort("epoch")
    # Interpolated: 30 s of orbit is straight to within 1 km.
    grid = np.arange(times_sec.min() - 30, times_sec.max() + 60, 30, dtype=np.float64)
    at = orbit.ephemeris(tles, [datetime.fromtimestamp(float(t), UTC) for t in grid])
    known = at["latitude_deg"].is_not_null().to_numpy()
    if not known.any():
        msg = "No TLE from before the times to plan."
        raise LookupError(msg)
    ecef = pointing.geodetic_to_ecef_m(
        at["latitude_deg"].to_numpy()[known],
        at["longitude_deg"].to_numpy()[known],
        tles["altitude_km"][-1] * 1000.0,
    )
    return np.stack(
        [np.interp(times_sec, grid[known], ecef[:, k]) for k in range(3)], axis=-1
    )


def _bands(sat_m: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """The elevation band of the satellite, seen from `lat`, `lon`."""
    to_sat = sat_m - pointing.geodetic_to_ecef_m(lat, lon, 0.0)
    up = np.sum(to_sat * pointing.up_vector(lat, lon), axis=-1)
    elevation = np.degrees(np.arcsin(up / np.linalg.norm(to_sat, axis=-1)))
    return np.clip(elevation // _BAND_DEG, 0, _BANDS - 1).astype(np.int64)


def _beacons_sent(data_dir: Path, since: datetime) -> pl.DataFrame:
    """Every basic beacon sent, in order: when (`t`, Unix), and the ids of the
    observations that heard it -- none for those only known of by the count."""
    heard = (
        pl.scan_parquet(data_dir / step_3_pipeline.OUTPUT_FILENAME)
        .filter(
            pl.col("csp_crc_valid"),
            pl.col("received_at") >= since,
            pl.col("packet_type") == "BEACON_BASIC",
            pl.col("total_beacon_count_since_boot").is_not_null(),
        )
        .select(
            t=pl.col("received_at").dt.epoch("us") / 1e6,
            n=pl.col("total_beacon_count_since_boot"),
            ids=pl.col("observation_ids").str.json_decode(pl.List(pl.Int64)),
        )
        .collect()
        .sort("t")
        # One beacon can be there twice, as heard slightly differently.
        .group_by(pl.col("n").rle_id().alias("beacon"), maintain_order=True)
        .agg(
            pl.col("t", "n").first(),
            pl.col("ids").list.explode(keep_nulls=False, empty_as_null=False).unique(),
        )
    )
    t, n = heard["t"].to_numpy(), heard["n"].to_numpy()
    unheard: list[np.ndarray] = [
        a + (b - a) * np.arange(1, count) / count
        for a, b, count in zip(t, t[1:], np.diff(n), strict=False)
        if count > 1 and BEACON_PERIOD_SEC[0] < (b - a) / count < BEACON_PERIOD_SEC[1]
    ]
    return pl.concat(
        [
            heard.select("t", "ids"),
            pl.DataFrame({"t": np.concatenate([np.empty(0), *unheard])}).with_columns(
                ids=pl.lit([], pl.List(pl.Int64))
            ),
        ]
    ).sort("t")


def station_scores(data_dir: Path, since: datetime | None = None) -> StationScores:
    """Each SatNOGS station's chance of hearing a packet, from the beacons sent
    during its observations since `since` (default `STATION_SCORE_HISTORY` ago).

    Raises:
        LookupError: If source step 1 hasn't fetched the TLE history yet.
    """
    since = since or datetime.now(UTC) - STATION_SCORE_HISTORY
    observations = (
        pl.scan_parquet(data_dir / "raw_observations.parquet")
        .filter(pl.col("end") >= since)
        .select(
            "id",
            "ground_station",
            "station_name",
            "station_lat",
            "station_lng",
            start=pl.col("start").dt.epoch("us") / 1e6,
            end=pl.col("end").dt.epoch("us") / 1e6,
        )
        .drop_nulls(["station_lat", "station_lng"])
        .collect()
    )
    beacons = _beacons_sent(data_dir, since)
    if beacons.is_empty() or observations.is_empty():
        return StationScores(pl.DataFrame(schema=_TABLE_SCHEMA), {}, np.zeros(_BANDS))
    t = beacons["t"].to_numpy()
    heard = (
        beacons.with_row_index("beacon")
        .explode("ids", empty_as_null=False)
        .select(id="ids", beacon=pl.col("beacon").cast(pl.Int64), heard=pl.lit(1))
    )
    # A row per beacon sent during each observation.
    pairs = (
        observations.with_columns(
            first=np.searchsorted(t, observations["start"].to_numpy()),
            stop=np.searchsorted(t, observations["end"].to_numpy(), side="right"),
        )
        .filter(pl.col("first") < pl.col("stop"))
        .with_columns(beacon=pl.int_ranges("first", "stop"))
        .explode("beacon", empty_as_null=False)
        .join(heard, on=["id", "beacon"], how="left")
        .with_columns(pl.col("heard").fill_null(0))
    )
    if pairs.is_empty():
        return StationScores(pl.DataFrame(schema=_TABLE_SCHEMA), {}, np.zeros(_BANDS))
    sat_m = _positions_m(data_dir, t)[pairs["beacon"].to_numpy()]
    bands = _bands(
        sat_m, pairs["station_lat"].to_numpy(), pairs["station_lng"].to_numpy()
    )

    stations, index = np.unique(pairs["ground_station"].to_numpy(), return_inverse=True)
    sent_by_band = np.zeros((len(stations), _BANDS))
    heard_by_band = np.zeros((len(stations), _BANDS))
    np.add.at(sent_by_band, (index, bands), 1)
    np.add.at(heard_by_band, (index, bands), pairs["heard"].to_numpy())
    average = heard_by_band.sum(0) / np.maximum(sent_by_band.sum(0), 1)
    # How much better than average it is, over all its bands.
    skill = (heard_by_band.sum(1) + 1) / (sent_by_band @ average + 1)
    prior = np.minimum(0.95, skill[:, None] * average)
    rates = (heard_by_band + _PRIOR_BEACONS * prior) / (sent_by_band + _PRIOR_BEACONS)

    table = (
        pairs.group_by("ground_station")
        .agg(
            pl.col("station_name").last(),
            observations=pl.col("id").n_unique(),
            sent=pl.len(),
            heard=pl.col("heard").sum(),
            score=pl.col("heard").mean(),
        )
        .join(
            pl.DataFrame(
                {"ground_station": stations, "low": rates[:, 1], "high": rates[:, -1]}
            ),
            on="ground_station",
        )
        .select(pl.col(k).cast(v) for k, v in _TABLE_SCHEMA.items())
        .sort("score", "sent", descending=True)
    )
    return StationScores(
        table, dict(zip(stations.tolist(), rates, strict=True)), average
    )


_TABLE_SCHEMA: Final = {
    "ground_station": pl.Int64,
    "station_name": pl.String,
    "observations": pl.Int64,
    "sent": pl.Int64,
    "heard": pl.Int64,
    "score": pl.Float64,
    "low": pl.Float64,
    "high": pl.Float64,
}


def hearing_chance(
    data_dir: Path, scores: StationScores, start: datetime, end: datetime
) -> np.ndarray:
    """The chance that at least one station scheduled to listen hears a packet
    sent at `start`, and every `STEP_SEC` after it until `end`.

    Raises:
        LookupError: If source step 1 or 2 hasn't fetched the TLE history or the
            schedule yet.
    """
    path = data_dir / source_step_2_pipeline.OUTPUT_FILENAME
    if not path.exists():
        msg = f"No SatNOGS schedule yet -- run source step 2 (it writes {path.name})."
        raise LookupError(msg)
    times = np.arange(start.timestamp(), end.timestamp(), STEP_SEC)
    missed = np.ones(len(times))
    if not len(times):
        return missed
    sat_m = _positions_m(data_dir, times)
    listening = (
        pl.read_parquet(path)
        .drop_nulls(["station_lat", "station_lng"])
        .select(
            "ground_station_id",
            "station_lat",
            "station_lng",
            pl.col("start").dt.epoch("us") / 1e6,
            pl.col("end").dt.epoch("us") / 1e6,
        )
    )
    for station, lat, lon, a, b in listening.iter_rows():
        during = slice(*np.searchsorted(times, [a, b]))
        bands = _bands(sat_m[during], lat, lon)
        missed[during] *= 1 - scores.chances.get(station, scores.average)[bands]
    return 1 - missed
