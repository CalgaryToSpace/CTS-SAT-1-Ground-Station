from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline.step_13_fetch_satnogs_schedule import (
    pipeline as step_13_pipeline,
)


def test_run_writes_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    observations: list[dict[str, object]] = [
        {
            "id": 7,
            "ground_station": 3,
            "start": "2026-10-25T17:10:00Z",
            "end": "2026-10-25T17:20:00Z",
        }
    ]

    def fetch(*_a: object, **_k: object) -> list[dict[str, object]]:
        return observations

    monkeypatch.setattr(step_13_pipeline, "fetch_all_observations", fetch)
    step_13_pipeline.run(data_dir=tmp_path)
    df = pl.read_parquet(tmp_path / step_13_pipeline.OUTPUT_FILENAME)
    assert df["start"].to_list() == [datetime(2026, 10, 25, 17, 10, tzinfo=UTC)]

    # A failed refetch keeps the old file.
    def fail(*_a: object, **_k: object) -> None:
        raise OSError

    monkeypatch.setattr(step_13_pipeline, "fetch_all_observations", fail)
    monkeypatch.setattr(step_13_pipeline, "REFRESH_INTERVAL", timedelta(0))
    step_13_pipeline.run(data_dir=tmp_path)
    assert pl.read_parquet(tmp_path / step_13_pipeline.OUTPUT_FILENAME).height == 1
