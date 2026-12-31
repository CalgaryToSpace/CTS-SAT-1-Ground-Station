from datetime import UTC, datetime
from pathlib import Path

import orjson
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


def test_decoder_tool_stats_counts_what_only_one_decoder_found(tmp_path: Path) -> None:
    askew, sso, live = (
        "askew_demod_from_file",
        "sso_rx_replay",
        "satnogs_client_live_data",
    )

    def write_packets(packets: list[tuple[bool, list[tuple[int, str]]]]) -> None:
        pl.DataFrame(
            {
                "csp_crc_valid": [valid for valid, _ in packets],
                "sources": [
                    orjson.dumps(
                        [{"observation_id": o, "decoder": d} for o, d in sources]
                    ).decode()
                    for _, sources in packets
                ],
            }
        ).write_parquet(tmp_path / pipeline_status.DISTINCT_PACKETS_FILENAME)

    packets = [
        (True, [(1, askew), (1, sso), (1, live)]),
        (True, [(1, askew), (1, askew), (3, askew)]),  # Twice, still only askew.
        (True, [(1, live)]),
        (True, [(2, live)]),  # Recording 2's audio decodes to nothing.
        (True, [(3, sso)]),  # Recording 3 has no live data.
        (False, [(1, sso)]),  # Bad CRC: not counted.
    ]
    write_packets(packets)
    run_at = datetime(2026, 1, 1, tzinfo=UTC)
    pl.DataFrame(
        {
            "decoder": [askew, askew, "never_finds_any"],
            "run_at": [run_at, run_at, run_at],
            "decoder_runtime_ms": [10, None, 30],
            "version": ["v1", "v1", "v1"],
            "error": [None, "exited with code 1", None],
        }
    ).write_parquet(tmp_path / pipeline_status.DECODER_RUNS_FILENAME)

    stats = pipeline_status.decoder_tool_stats(tmp_path)
    assert [
        (s.decoder, s.found_count, s.only_count, s.only_usable_audio_count)
        for s in stats
    ] == [
        (live, 3, 2, 1),
        (askew, 2, 1, 1),
        (sso, 2, 1, 0),
        ("never_finds_any", 0, 0, 0),
    ]
    assert stats[0].found_share == 3 / 5
    assert (stats[1].failed_run_count, stats[1].run_count) == (1, 2)
    assert stats[1].avg_runtime_ms == 10
    assert stats[0].last_run_at is None

    # A file from before step 1 recorded each decoder's own runtime.
    runs_path = tmp_path / pipeline_status.DECODER_RUNS_FILENAME
    pl.read_parquet(runs_path).drop("decoder_runtime_ms").write_parquet(runs_path)
    stats = pipeline_status.decoder_tool_stats(tmp_path)
    assert (stats[1].run_count, stats[1].avg_runtime_ms) == (2, None)

    # The cached counts follow the file being rewritten.
    write_packets(packets[:1])
    assert all(s.only_count == 0 for s in pipeline_status.decoder_tool_stats(tmp_path))


def test_decoder_tool_stats_without_any_files(tmp_path: Path) -> None:
    assert pipeline_status.decoder_tool_stats(tmp_path) == []
