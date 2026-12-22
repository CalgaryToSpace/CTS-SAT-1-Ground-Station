from datetime import UTC, datetime

from cts1_mo_tools.cts1_processing_pipeline import daemon, daemon_signals
from cts1_mo_tools.cts1_processing_pipeline.web_ui.export_page import (
    PIPELINE_FLOWCHART,
    duckdb_bootstrap_sql,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui.export_tables import (
    TABLE_SPECS,
    TableSpec,
)


def test_flowchart_has_every_table() -> None:
    # The flowchart is kept by hand -- see `PIPELINE_FLOWCHART`.
    missing = [s.key for s in TABLE_SPECS if f'[("{s.key}")]' not in PIPELINE_FLOWCHART]
    assert not missing


def test_flowchart_has_every_step() -> None:
    missing = [
        step
        for step in daemon.STEP_NAMES
        if f'"{daemon_signals.step_label(step)}\\n' not in PIPELINE_FLOWCHART
    ]
    assert not missing


def test_duckdb_bootstrap_sql() -> None:
    a, b, c = (
        TableSpec(key, step, "", "", None, has_packet_type=False)
        for key, step in [("a", "Step 0"), ("b", "Step 0"), ("c", "Step 1")]
    )
    urls = {
        "a": ["/raw-export/a.parquet"],
        "b": ["/raw-export/b.parquet"],
        "c": ["/raw-export/c/2026-10.parquet", "/raw-export/c/2026-11.parquet"],
    }
    sql = duckdb_bootstrap_sql(
        "https://x.test/", {a: ["a1"], b: ["b1"], c: ["c1", "c2"]}, urls
    )
    view = (
        "CREATE OR REPLACE VIEW {0} AS SELECT *\n"
        "FROM read_parquet(['https://x.test/raw-export/{0}.parquet']);"
    )
    assert sql.splitlines() == [
        "-- Step 0",
        *view.format("a").splitlines(),
        *view.format("b").splitlines(),
        "",
        "-- Step 1",
        "CREATE OR REPLACE VIEW c AS SELECT *",
        "FROM read_parquet(["
        "'https://x.test/raw-export/c/2026-10.parquet', "
        "'https://x.test/raw-export/c/2026-11.parquet']);",
        "",
        "-- Step 0",
        "SELECT *",
        "FROM a;",
        "SELECT *",
        "FROM b;",
        "",
        "-- Step 1",
        "SELECT *",
        "FROM c;",
    ]


def test_duckdb_bootstrap_sql_no_tables() -> None:
    assert duckdb_bootstrap_sql("https://x.test", {}, {}) == (
        "-- No exported tables selected."
    )


def test_duckdb_bootstrap_sql_filters() -> None:
    typed = TableSpec(
        "typed",
        "Step 3",
        "",
        "",
        "received_at",
        has_packet_type=True,
        lineage_columns=("sources",),
    )
    untimed = TableSpec("untimed", "Step 4", "", "", None, has_packet_type=False)
    columns = {typed: ["received_at", "packet_type", "sources"], untimed: ["x"]}
    urls = {"typed": ["/t.parquet"], "untimed": ["/u.parquet"]}
    start = datetime(2026, 12, 1, tzinfo=UTC)
    end = datetime(2026, 12, 2, 12, 30, tzinfo=UTC)
    packet_types = ["beacon", "log"]
    where = (
        "\nWHERE \"received_at\" >= TIMESTAMPTZ '2026-12-01 00:00:00+00'"
        " AND \"received_at\" <= TIMESTAMPTZ '2026-12-02 12:30:00+00'"
        " AND \"packet_type\" IN ('beacon', 'log');"
    )

    sql = duckdb_bootstrap_sql(
        "https://x.test",
        columns,
        urls,
        include_lineage_columns=False,
        start=start,
        end=end,
        packet_types=packet_types,
    )
    assert 'SELECT * EXCLUDE ("sources")\nFROM typed' + where in sql
    assert "SELECT *\nFROM untimed;" in sql  # No time column/packet type.

    sql = duckdb_bootstrap_sql(
        "https://x.test",
        columns,
        urls,
        list_columns=True,
        start=start,
        end=end,
        packet_types=packet_types,
    )
    assert 'SELECT "received_at", "packet_type", "sources"\nFROM typed' + where in sql
    assert 'SELECT "x"\nFROM untimed;' in sql

    sql = duckdb_bootstrap_sql("https://x.test", columns, urls, packet_types=[])
    assert "SELECT *\nFROM typed\nWHERE FALSE;" in sql
    assert "SELECT *\nFROM untimed;" in sql


def test_duckdb_bootstrap_sql_non_null_columns() -> None:
    a, b = (
        TableSpec(key, "Step 0", "", "", None, has_packet_type=False)
        for key in ("a", "b")
    )
    columns = {a: ["x", "y", "z"], b: ["x"]}
    urls = {"a": ["/a.parquet"], "b": ["/b.parquet"]}
    non_null = {"a": frozenset({"x", "z"}), "b": None}

    sql = duckdb_bootstrap_sql(
        "https://x.test", columns, urls, non_null_columns=non_null
    )
    assert 'SELECT * EXCLUDE ("y")\nFROM a;' in sql
    assert "SELECT *\nFROM b;" in sql

    sql = duckdb_bootstrap_sql(
        "https://x.test", columns, urls, list_columns=True, non_null_columns=non_null
    )
    assert 'SELECT "x", "z"\nFROM a;' in sql
    assert 'SELECT "x"\nFROM b;' in sql
