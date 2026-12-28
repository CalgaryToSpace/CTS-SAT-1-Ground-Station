from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.web_ui import station_scores

from .test_overpasses import TLE_ROW

T0 = TLE_ROW["epoch"].replace(microsecond=0) + timedelta(hours=1)
MINUTE = timedelta(minutes=1)


def _write_data(data_dir: Path) -> None:
    pl.DataFrame([TLE_ROW]).write_parquet(data_dir / "tle_history.parquet")
    under = orbit.ephemeris(pl.DataFrame([TLE_ROW]), [T0 + 2 * MINUTE]).row(
        0, named=True
    )
    station = {
        "station_lat": under["latitude_deg"],  # Right overhead at 2 min.
        "station_lng": under["longitude_deg"],
    }
    pl.DataFrame(
        [
            {"id": 1, "ground_station": 10, "station_name": "lone"} | station,
            {"id": 2, "ground_station": 20, "station_name": "deaf"} | station,
        ]
    ).with_columns(start=pl.lit(T0), end=pl.lit(T0 + 4 * MINUTE)).write_parquet(
        data_dir / "raw_observations.parquet"
    )
    # One beacon every 20 s; station 10 alone heard every other one.
    pl.DataFrame(
        {
            "received_at": [T0 + timedelta(seconds=40 * i) for i in range(7)],
            "total_beacon_count_since_boot": [100 + 2 * i for i in range(7)],
            "observation_ids": ["[1]"] * 7,
        }
    ).with_columns(
        csp_crc_valid=True, packet_type=pl.lit("BEACON_BASIC")
    ).write_parquet(data_dir / "everything_decoded.parquet")
    pl.DataFrame(
        {
            "observation_id": [3],
            "ground_station_id": [10],
            "start": [T0 + MINUTE],
            "end": [T0 + 3 * MINUTE],
        }
    ).with_columns(**{k: pl.lit(v) for k, v in station.items()}).write_parquet(
        data_dir / "satnogs_schedule.parquet"
    )


def test_station_scores_lone_station(tmp_path: Path) -> None:
    _write_data(tmp_path)
    scores = station_scores.station_scores(tmp_path, since=T0 - MINUTE)
    # Known by the count: 6 more beacons were sent, that nobody heard.
    assert scores.table.select("ground_station", "sent", "heard").rows() == [
        (10, 13, 7),
        (20, 13, 0),
    ]
    assert (scores.chances[10] >= scores.chances[20]).all()

    chance = station_scores.hearing_chance(tmp_path, scores, T0, T0 + 4 * MINUTE)
    listening = np.zeros(24, dtype=bool)
    listening[6:18] = True  # 1-3 min.
    assert (chance[~listening] == 0).all()
    assert chance[12] == pytest.approx(scores.chances[10][-1])  # Overhead.


def test_station_scores_without_data(tmp_path: Path) -> None:
    _write_data(tmp_path)
    scores = station_scores.station_scores(
        tmp_path, since=datetime(2100, 1, 1, tzinfo=UTC)
    )
    assert scores.table.is_empty()
    (tmp_path / "satnogs_schedule.parquet").unlink()
    with pytest.raises(LookupError, match="source step 2"):
        station_scores.hearing_chance(tmp_path, scores, T0, T0 + MINUTE)
