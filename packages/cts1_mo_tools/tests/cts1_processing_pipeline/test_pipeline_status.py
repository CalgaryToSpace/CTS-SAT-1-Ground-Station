from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from cts1_mo_tools.cts1_processing_pipeline.web_ui import pipeline_status


def test_table_freshness_reads_files_and_partitioned_dirs(tmp_path: Path) -> None:
    # Naive on purpose: read back as UTC.
    naive = [datetime(2026, 1, 1), datetime(2026, 1, 2)]  # noqa: DTZ001
    pl.DataFrame({"t": naive}).write_parquet(tmp_path / "flat.parquet")
    (tmp_path / "parts.parquet").mkdir()
    for partition, day in (("2026-01", 3), ("2026-02", 4)):
        pl.DataFrame({"t": [datetime(2026, 1, day, tzinfo=UTC)]}).write_parquet(
            tmp_path / "parts.parquet" / f"{partition}.parquet"
        )

    flat, parts, missing, wrong_col = pipeline_status.table_freshness(
        tmp_path,
        [
            ("Step A", "flat.parquet", "t"),
            ("Step B", "parts.parquet", "t"),
            ("Step C", "missing.parquet", "t"),
            ("Step D", "flat.parquet", "no_such_column"),
        ],
    )

    assert (flat.row_count, flat.latest_row_at) == (2, datetime(2026, 1, 2, tzinfo=UTC))
    assert flat.last_written_at is not None
    assert (parts.row_count, parts.latest_row_at) == (
        2,
        datetime(2026, 1, 4, tzinfo=UTC),
    )
    assert parts.last_written_at is not None
    assert (missing.row_count, missing.last_written_at, missing.latest_row_at) == (
        0,
        None,
        None,
    )
    assert wrong_col.latest_row_at is None
