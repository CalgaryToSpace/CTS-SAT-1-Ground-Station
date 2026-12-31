"""Loading + shaping pipeline-health data for the web UI's Pipeline Status
page: row counts and freshness timestamps at every stage (step 1's raw
SatNOGS observations/packets/decoder runs, step 2's deduplicated distinct
packets, step 3's fully decoded packets, step 6's detected satellite
events, step 4's reassembled telecommand responses), plus a per-decoder-tool scoreboard.

Pure data layer: no NiceGUI/rendering concerns live here, just polars -- see
`data.py` for the analogous loader over step 3's final
`everything_decoded.parquet` alone.
"""

from __future__ import annotations

__all__ = [
    "DECODED_PACKETS_FILENAME",
    "DECODER_RUNS_FILENAME",
    "DEFAULT_DATA_DIR",
    "DISTINCT_PACKETS_FILENAME",
    "LISTING_HISTORY_FILENAME",
    "LISTING_WINDOWS_FILENAME",
    "RAW_OBSERVATIONS_FILENAME",
    "RAW_PACKETS_FILENAME",
    "SATELLITE_EVENTS_FILENAME",
    "TCMD_RESPONSES_FILENAME",
    "DecoderToolStats",
    "PacketCompletenessSummary",
    "PipelineCounts",
    "TableFreshness",
    "decoder_tool_stats",
    "latest_packets",
    "packet_completeness_summary",
    "pipeline_counts",
    "table_freshness",
]

import functools
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import polars as pl

from cts1_mo_tools.cts1_processing_pipeline import partitions
from cts1_mo_tools.cts1_processing_pipeline.step_0_list_observations import (
    db as step_0_db,
)
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate import (
    db as step_1_db,
)
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate import (
    pipeline as step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_2_deduplicate_packets import (
    pipeline as step_2_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_4_reassemble_tcmd_responses import (
    pipeline as step_4_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_6_detect_satellite_events import (
    pipeline as step_6_pipeline,
)

from .data import newest_rows

if TYPE_CHECKING:
    from collections.abc import Iterable
    from datetime import timedelta
    from pathlib import Path

# Every one of these lives in the same output directory as steps 0/1's
# DuckDB exports -- see each of those steps' `db.export_parquets` and
# `step_2_deduplicate_packets.pipeline` for where each is written.
DEFAULT_DATA_DIR = step_1_pipeline.DEFAULT_DATA_DIR
RAW_OBSERVATIONS_FILENAME = f"{step_0_db.RAW_OBSERVATIONS_TABLE}.parquet"
LISTING_WINDOWS_FILENAME = f"{step_0_db.LISTING_WINDOWS_TABLE}.parquet"
LISTING_HISTORY_FILENAME = f"{step_0_db.LISTING_HISTORY_TABLE}.parquet"
RAW_PACKETS_FILENAME = f"{step_1_db.RAW_PACKETS_TABLE}.parquet"
DECODER_RUNS_FILENAME = f"{step_1_db.DECODER_RUNS_TABLE}.parquet"
DISTINCT_PACKETS_FILENAME = step_2_pipeline.OUTPUT_FILENAME
DECODED_PACKETS_FILENAME = step_3_pipeline.OUTPUT_FILENAME
SATELLITE_EVENTS_FILENAME = step_6_pipeline.OUTPUT_FILENAME
TCMD_RESPONSES_FILENAME = step_4_pipeline.OUTPUT_FILENAME


def _scan(path: Path) -> pl.LazyFrame | None:
    """Lazily open `path`, or None if that pipeline stage hasn't produced it
    yet -- every function below treats a missing file as "zero rows, no
    freshness timestamp" rather than raising, since a fresh checkout or a
    pipeline that hasn't reached that stage yet is a normal state to render.
    """
    if not path.exists():
        return None
    return pl.scan_parquet(path)


def _row_count(lf: pl.LazyFrame | None) -> int:
    if lf is None:
        return 0
    return lf.select(pl.len()).collect().item()


def _max_datetime(lf: pl.LazyFrame | None, column: str) -> datetime | None:
    if lf is None:
        return None
    return lf.select(pl.col(column).max()).collect().item()


def _file_mtime(path: Path) -> datetime | None:
    """When `path` was last written, or None if it doesn't exist yet.

    Step 3 rewrites `everything_decoded.parquet` from scratch on every run
    (no per-row "decoded at" column -- see its pipeline module), so the
    file's own mtime is the only freshness signal for "when did step 3 last
    run" available without changing that file's schema.
    """
    if not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


@dataclass(frozen=True, slots=True)
class PipelineCounts:
    """At-a-glance row counts + freshness timestamps for every pipeline
    stage, so a stalled or broken step shows up as a stale timestamp or a
    zero count instead of silently vanishing into "everything looks fine"
    charts.

    `total_distinct_packets` and `total_decoded_packets` should normally be
    equal (step 3 just adds decoded fields to every one of step 2's rows,
    dropping none) -- a gap between them means step 3 hasn't caught up to
    step 2's latest output yet.
    """

    total_observations: int
    total_raw_decodes: int
    total_distinct_packets: int
    total_decoded_packets: int
    total_satellite_events: int
    total_tcmd_responses: int
    latest_observation_end: datetime | None
    latest_packet_received_at: datetime | None
    latest_packet_ingested_at: datetime | None
    latest_decoder_run_at: datetime | None
    latest_decoded_at: datetime | None
    latest_satellite_events_at: datetime | None
    latest_tcmd_responses_at: datetime | None

    @property
    def decode_backlog(self) -> int:
        """How many of step 2's distinct packets step 3 hasn't decoded yet."""
        return max(0, self.total_distinct_packets - self.total_decoded_packets)


def pipeline_counts(data_dir: Path = DEFAULT_DATA_DIR) -> PipelineCounts:
    """Row counts + freshness timestamps for every pipeline stage, all found
    by fixed filename inside `data_dir`.
    """
    raw_observations_lf = _scan(data_dir / RAW_OBSERVATIONS_FILENAME)
    raw_packets_lf = _scan(data_dir / RAW_PACKETS_FILENAME)
    distinct_packets_lf = _scan(data_dir / DISTINCT_PACKETS_FILENAME)
    decoder_runs_lf = _scan(data_dir / DECODER_RUNS_FILENAME)
    decoded_packets_path = data_dir / DECODED_PACKETS_FILENAME
    decoded_packets_lf = _scan(decoded_packets_path)
    satellite_events_path = data_dir / SATELLITE_EVENTS_FILENAME
    satellite_events_lf = _scan(satellite_events_path)
    tcmd_responses_path = data_dir / TCMD_RESPONSES_FILENAME
    tcmd_responses_lf = _scan(tcmd_responses_path)

    return PipelineCounts(
        total_observations=_row_count(raw_observations_lf),
        total_raw_decodes=_row_count(raw_packets_lf),
        total_distinct_packets=_row_count(distinct_packets_lf),
        total_decoded_packets=_row_count(decoded_packets_lf),
        total_satellite_events=_row_count(satellite_events_lf),
        total_tcmd_responses=_row_count(tcmd_responses_lf),
        latest_observation_end=_max_datetime(raw_observations_lf, "end"),
        latest_packet_received_at=_max_datetime(raw_packets_lf, "received_at"),
        latest_packet_ingested_at=_max_datetime(raw_packets_lf, "ingested_at"),
        latest_decoder_run_at=_max_datetime(decoder_runs_lf, "run_at"),
        latest_decoded_at=_file_mtime(decoded_packets_path),
        latest_satellite_events_at=_file_mtime(satellite_events_path),
        latest_tcmd_responses_at=_file_mtime(tcmd_responses_path),
    )


def _last_written(path: Path) -> datetime | None:
    """`_file_mtime`, but for a day-partitioned output directory (see
    `partitions`) the newest partition file's mtime -- a directory's own
    mtime only moves when a partition file is added, not rewritten.
    """
    if path.is_dir():
        return max(
            (datetime.fromtimestamp(p.stat().st_mtime, tz=UTC) for p in path.iterdir()),
            default=None,
        )
    return _file_mtime(path)


@dataclass(frozen=True, slots=True)
class TableFreshness:
    """One output table's row in the page's freshness table: when its step
    last wrote it, and the newest value of its per-row time column.
    """

    step: str
    filename: str
    time_column: str | None
    row_count: int
    last_written_at: datetime | None
    latest_row_at: datetime | None


def table_freshness(
    data_dir: Path, tables: Iterable[tuple[str, str, str | None]]
) -> list[TableFreshness]:
    """A `TableFreshness` per `(step, filename, time_column)` -- callers pass
    `export_tables.TABLE_SPECS`'s fields (not imported here: that module
    imports this one).
    """
    out: list[TableFreshness] = []
    for step, filename, time_column in tables:
        lf = _scan(data_dir / filename)
        latest = None
        if (
            lf is not None
            and time_column is not None
            and time_column in lf.collect_schema()
        ):
            latest = _max_datetime(lf, time_column)
            if latest is not None and latest.tzinfo is None:
                latest = latest.replace(tzinfo=UTC)
        out.append(
            TableFreshness(
                step=step,
                filename=filename,
                time_column=time_column,
                row_count=_row_count(lf),
                last_written_at=_last_written(data_dir / filename),
                latest_row_at=latest,
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class DecoderToolStats:
    """One decoder tool's row in the scoreboard, counted in *distinct*
    (post-dedup), CRC-valid packets.

    `only_count` is the score: the packets that would be lost without this
    decoder. `found_count` alone hides that, as the decoders mostly find the
    same packets.

    `only_usable_audio_count` is the fairer comparison of the decoders
    themselves: `only_count` within just the recordings that both an audio
    decoder and satnogs_client_live_data found something in. Most packets only
    the live data has are from recordings whose audio decodes to nothing.
    """

    decoder: str
    found_count: int
    found_share: float  # found_count / total distinct packets, 0..1
    only_count: int
    only_usable_audio_count: int
    run_count: int
    failed_run_count: int
    last_run_at: datetime | None
    last_version: str | None
    avg_runtime_ms: float | None  # Over the runs with a `decoder_runtime_ms`.


def _only_counts(finds: pl.DataFrame) -> dict[str, int]:
    """How many packets each decoder alone found, given (packet, decoder) rows."""
    return dict(
        finds.group_by("packet")
        .agg(pl.col("decoder").first(), n=pl.col("decoder").n_unique())
        .filter(pl.col("n") == 1)
        .group_by("decoder")
        .len()
        .iter_rows()
    )


@functools.lru_cache(maxsize=2)
def _decoder_finds(
    path: Path,
    version: datetime | None,  # noqa: ARG001 -- only part of the cache key
) -> tuple[int, dict[str, int], dict[str, int], dict[str, int]]:
    """The number of distinct packets at `path`, then by decoder:
    `DecoderToolStats`' `found_count`, `only_count` and
    `only_usable_audio_count`. Slow-ish (it parses every packet's `sources`),
    so kept until the pipeline rewrites `path`.
    """
    source = pl.Struct({"observation_id": pl.Int64, "decoder": pl.String})
    # One day's file at a time: parsing every packet's `sources` at once takes
    # gigabytes of memory.
    parts: list[pl.DataFrame] = []
    total = 0
    for file in partitions.partition_files(path).values() or [path]:
        packets = (
            pl.scan_parquet(file)
            .filter(pl.col("csp_crc_valid"))
            .select(pl.col("sources").str.json_decode(pl.List(source)))
            .collect()
        )
        parts.append(
            packets.lazy()
            .with_row_index("packet", offset=total)
            .explode("sources", empty_as_null=False)
            .unnest("sources")
            .with_columns(pl.col("decoder").cast(pl.Categorical))
            .unique()
            .collect()
        )
        total += packets.height
    finds = pl.concat(parts)
    is_live = pl.col("decoder") == step_2_pipeline.DEMOD_DECODER
    usable = (
        finds.group_by("observation_id")
        .agg(has_live=is_live.any(), has_audio=(~is_live).any())
        .filter("has_live", "has_audio")
    )
    return (
        total,
        dict(finds.group_by("decoder").agg(pl.col("packet").n_unique()).iter_rows()),
        _only_counts(finds),
        _only_counts(finds.join(usable, on="observation_id", how="semi")),
    )


def decoder_tool_stats(data_dir: Path = DEFAULT_DATA_DIR) -> list[DecoderToolStats]:
    """One `DecoderToolStats` per decoder tool with a distinct packet or a
    recorded run, sorted by `only_count` descending.
    """
    distinct_path = data_dir / DISTINCT_PACKETS_FILENAME
    total, found, only, only_usable = (
        _decoder_finds(distinct_path, _last_written(distinct_path))
        if distinct_path.exists()
        else (0, {}, {}, {})
    )

    runs_lf = _scan(data_dir / DECODER_RUNS_FILENAME)
    if runs_lf is not None and "decoder_runtime_ms" not in runs_lf.collect_schema():
        # Written before step 1 recorded it.
        runs_lf = runs_lf.with_columns(decoder_runtime_ms=pl.lit(None, pl.Int32))
    runs = (
        {
            row["decoder"]: row
            for row in runs_lf.group_by("decoder")
            .agg(
                pl.len().alias("run_count"),
                pl.col("error").is_not_null().sum().alias("failed_run_count"),
                pl.col("run_at").max().alias("last_run_at"),
                pl.col("decoder_runtime_ms").mean().alias("avg_runtime_ms"),
                pl.col("version").sort_by("run_at").last().alias("last_version"),
            )
            .collect()
            .iter_rows(named=True)
        }
        if runs_lf is not None
        else {}
    )

    stats: list[DecoderToolStats] = []
    for decoder in sorted(found.keys() | runs.keys()):
        run = runs.get(decoder, {})
        found_count = found.get(decoder, 0)
        stats.append(
            DecoderToolStats(
                decoder=decoder,
                found_count=found_count,
                found_share=found_count / total if total else 0.0,
                only_count=only.get(decoder, 0),
                only_usable_audio_count=only_usable.get(decoder, 0),
                run_count=run.get("run_count", 0),
                failed_run_count=run.get("failed_run_count", 0),
                last_run_at=run.get("last_run_at"),
                last_version=run.get("last_version"),
                avg_runtime_ms=run.get("avg_runtime_ms"),
            )
        )
    stats.sort(key=lambda s: s.only_count, reverse=True)
    return stats


def latest_packets(path: Path, n: int = 25) -> pl.DataFrame:
    """The `n` most recently received packets of any type, newest first --
    unlike `data.latest_beacons`, this isn't restricted to beacon packets,
    since the point here is "is *anything* still coming down."
    """
    lf = _scan(path)
    if lf is None:
        return pl.DataFrame()
    return newest_rows(lf, n)


@dataclass(frozen=True, slots=True)
class PacketCompletenessSummary:
    """Whole-history completeness signal, independent of whatever window a
    "most recent packets" table happens to show: the very first packet
    ever received, and the largest gap between any two consecutive
    packets across the *entire* history -- a dropout sitting a thousand
    rows back would never show up if this were computed over just the
    latest handful of rows.
    """

    first_received_at: datetime | None
    largest_gap: timedelta | None
    largest_gap_from: datetime | None  # the packet right before the gap
    largest_gap_to: datetime | None  # the packet right after the gap


def packet_completeness_summary(path: Path) -> PacketCompletenessSummary:
    """Compute `PacketCompletenessSummary` over every row at `path`.

    Stays lazy end-to-end -- sorts the full `received_at` column, pairs
    each row with the one before it, then reduces straight to a
    single-row aggregation, so this never materializes more than one
    row's worth of history into memory regardless of how large the
    pipeline's packet history has grown.
    """
    lf = _scan(path)
    if lf is None:
        return PacketCompletenessSummary(None, None, None, None)

    lf = lf.sort("received_at").select(
        pl.col("received_at"),
        pl.col("received_at").shift(1).alias("_prev_received_at"),
        pl.col("received_at").diff().alias("_gap"),
    )
    lf = lf.select(
        pl.col("received_at").first().alias("first_received_at"),
        pl.col("_gap").max().alias("largest_gap"),
        pl.col("_prev_received_at")
        .sort_by(pl.col("_gap"), descending=True, nulls_last=True)
        .first()
        .alias("largest_gap_from"),
        pl.col("received_at")
        .sort_by(pl.col("_gap"), descending=True, nulls_last=True)
        .first()
        .alias("largest_gap_to"),
    )
    row = lf.collect()

    first_received_at = row.item(0, "first_received_at")
    if first_received_at is None:
        return PacketCompletenessSummary(None, None, None, None)

    largest_gap = row.item(0, "largest_gap")
    has_gap = largest_gap is not None
    return PacketCompletenessSummary(
        first_received_at=first_received_at,
        largest_gap=largest_gap,
        largest_gap_from=row.item(0, "largest_gap_from") if has_gap else None,
        largest_gap_to=row.item(0, "largest_gap_to") if has_gap else None,
    )
