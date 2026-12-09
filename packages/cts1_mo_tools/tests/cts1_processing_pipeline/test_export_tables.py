import os
from pathlib import Path

import polars as pl
from cts1_mo_tools.cts1_processing_pipeline.web_ui.export_tables import (
    TableSpec,
    non_null_columns,
)

_TYPED = TableSpec(
    "typed",
    "Step 3",
    "",
    "typed.parquet",
    None,
    has_packet_type=True,
    lineage_columns=("sources",),
)
_PLAIN = TableSpec("plain", "Step 4", "", "plain.parquet", None, has_packet_type=False)


def test_non_null_columns_by_packet_type(tmp_path: Path) -> None:
    pl.DataFrame(
        {
            "packet_type": ["A", "A", "B"],
            "a_only": [1, None, None],
            "b_only": [None, None, 2],
            "never": [None, None, None],
            "sources": [None, None, None],  # Lineage: never read, always kept.
        }
    ).write_parquet(tmp_path / _TYPED.filename)

    assert non_null_columns(_TYPED, tmp_path, ["A"]) == {
        "packet_type",
        "a_only",
        "sources",
    }
    assert non_null_columns(_TYPED, tmp_path, ["A", "B"]) == {
        "packet_type",
        "a_only",
        "b_only",
        "sources",
    }
    assert non_null_columns(_TYPED, tmp_path, None) == {
        "packet_type",
        "a_only",
        "b_only",
        "sources",
    }
    # No matching rows: keep everything, like the export does.
    assert non_null_columns(_TYPED, tmp_path, ["C"]) is None
    assert non_null_columns(_TYPED, tmp_path, []) is None


def test_non_null_columns_without_packet_type(tmp_path: Path) -> None:
    assert non_null_columns(_PLAIN, tmp_path, None) is None  # Not produced yet.

    path = tmp_path / _PLAIN.filename
    pl.DataFrame({"x": [1], "y": [None]}).write_parquet(path)
    assert non_null_columns(_PLAIN, tmp_path, ["A"]) == {"x"}

    # A rewritten file isn't served from the cache.
    pl.DataFrame({"x": [None], "y": [2.0]}).write_parquet(path)
    os.utime(path, ns=(1, 1))
    assert non_null_columns(_PLAIN, tmp_path, None) == {"y"}
