"""Loading, filtering, and exporting the pipeline's tables for the web UI's
Export Data page.

Pure data layer: no NiceGUI/rendering concerns live here, just polars (plus
duckdb for the two file-based container formats -- sqlite, duckdb -- that
polars doesn't natively write to).

`TABLE_SPECS` enumerates every parquet file the pipeline produces: the
numbered steps' in step order, then the source steps' -- see
`pipeline_status.py` for where each filename comes from, and the individual
step modules' docstrings for what each table actually contains.
"""

from __future__ import annotations

__all__ = [
    "EXPORT_FORMATS",
    "MAX_OUTPUT_BYTES",
    "MAX_ROWS_EXCEL",
    "MAX_ROWS_OTHER",
    "PACKET_TYPES",
    "TABLE_SPECS",
    "ExportFormat",
    "ExportResult",
    "TableSpec",
    "export_selected_tables",
    "load_filtered_table",
    "non_null_columns",
]

import functools
import io
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, assert_never

import polars as pl
import xlsxwriter  # pyright: ignore[reportMissingTypeStubs]

from cts1_mo_tools.cts1_decode_satnogs_packets import PACKET_TYPE_ENUM
from cts1_mo_tools.cts1_processing_pipeline import partitions
from cts1_mo_tools.cts1_processing_pipeline.common import (
    connect_duckdb,
    drop_timezones_for_excel,
)
from cts1_mo_tools.cts1_processing_pipeline.source_step_1_fetch_tle_history import (
    pipeline as source_step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.source_step_2_fetch_satnogs_schedule import (  # noqa: E501
    pipeline as source_step_2_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.source_step_3_archive_geomag_forecasts import (  # noqa: E501
    pipeline as source_step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_4_reassemble_tcmd_responses import (
    pipeline as step_4_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_5_collect_satellite_telemetry import (
    pipeline as step_5_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_6_detect_satellite_events import (
    pipeline as step_6_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_7_list_satellite_files import (
    pipeline as step_7_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_8_reassemble_downlinked_files import (
    pipeline as step_8_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_9_extract_mpi_frames import (
    pipeline as step_9_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_10_clean_mpi_frames import (
    pipeline as step_10_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_11_summarize_mpi_collections import (
    pipeline as step_11_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_12_detect_tx_outages import (
    pipeline as step_12_pipeline,
)

from . import pipeline_status

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

PACKET_TYPES: tuple[str, ...] = tuple(PACKET_TYPE_ENUM.categories)


@dataclass(frozen=True, slots=True)
class TableSpec:
    """One exportable table: where its parquet file lives, and how the
    Export Data page's filters apply to it.

    `time_column` is None for a table with no meaningful per-row timestamp
    (none currently, but a future addition might not have one) -- the time
    filter is silently skipped for it rather than erroring.

    `lineage_columns` are the (potentially huge) traceability columns
    tracing each row back to the raw decodes it came from -- dropped from
    the export unless explicitly asked for.
    """

    key: str
    step: str
    description: str
    filename: str
    time_column: str | None
    has_packet_type: bool
    lineage_columns: tuple[str, ...] = ()


# Step 2's JSON-list traceability columns (carried through into step 3's
# output too). `sources` in particular holds a full JSON object per
# contributing decode, and routinely dwarfs every other column combined.
# `decoders` is left out on purpose: it's at most a handful of short names,
# and handy for filtering/grouping by decoder.
_STEP_2_LINEAGE_COLUMNS: tuple[str, ...] = ("observation_ids", "sources")

TABLE_SPECS: tuple[TableSpec, ...] = (
    TableSpec(
        key="raw_observations",
        step="Step 0 -- List Observations",
        description=(
            "Every SatNOGS observation window fetched for the satellite "
            "(metadata only -- no packet content)."
        ),
        filename=pipeline_status.RAW_OBSERVATIONS_FILENAME,
        time_column="start",
        has_packet_type=False,
    ),
    TableSpec(
        key="observation_listing_windows",
        step="Step 0 -- List Observations",
        description=(
            "One row per 12h window of SatNOGS observations listed so far: "
            "when it was last listed, and whether it needs listing again."
        ),
        filename=pipeline_status.LISTING_WINDOWS_FILENAME,
        time_column="window_start",
        has_packet_type=False,
    ),
    TableSpec(
        key="observation_listing_history",
        step="Step 0 -- List Observations",
        description=(
            "One row per attempt at listing a 12h window of SatNOGS "
            "observations, including failed ones."
        ),
        filename=pipeline_status.LISTING_HISTORY_FILENAME,
        time_column="started_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="raw_packets",
        step="Step 1 -- Download & Demodulate",
        description=(
            "One row per (decoder, packet) decode attempt straight off the "
            "downlinked audio -- the same physical transmission commonly "
            "appears many times over, once per decoder/ground station that "
            "caught it."
        ),
        filename=pipeline_status.RAW_PACKETS_FILENAME,
        time_column="received_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="decoder_runs",
        step="Step 1 -- Download & Demodulate",
        description="One row per decoder tool invocation per observation.",
        filename=pipeline_status.DECODER_RUNS_FILENAME,
        time_column="run_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="distinct_packets_over_time",
        step="Step 2 -- Deduplicate Packets",
        description=(
            "raw_packets collapsed to one row per distinct received "
            "packet, each with a single best-guess received_at, "
            "transmitted_at_sat_clock (when it was sent by the satellite's "
            "own clock, interpolated between beacons and log messages) and "
            "traceability back to every observation/decoder that "
            "contributed to it."
        ),
        filename=pipeline_status.DISTINCT_PACKETS_FILENAME,
        time_column="received_at",
        has_packet_type=False,
        lineage_columns=_STEP_2_LINEAGE_COLUMNS,
    ),
    TableSpec(
        key="everything_decoded",
        step="Step 3 -- Decode Packets",
        description=(
            "distinct_packets_over_time plus every field the CTS-SAT-1 "
            "packet decoder could pull out of each packet's payload."
        ),
        filename=step_3_pipeline.OUTPUT_FILENAME,
        time_column="received_at",
        has_packet_type=True,
        lineage_columns=_STEP_2_LINEAGE_COLUMNS,
    ),
    TableSpec(
        key="reassembled_tcmd_responses",
        step="Step 4 -- Reassemble Telecommand Responses",
        description=(
            "TCMD_RESPONSE packets joined back together into one row per "
            "telecommand response, with never-received parts filled with "
            "'?' characters."
        ),
        filename=step_4_pipeline.OUTPUT_FILENAME,
        time_column="first_received_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="satellite_telemetry",
        step="Step 5 -- Collect Satellite Telemetry",
        description=(
            "Every beacon, GNSS sample and filesystem stats reading, one row "
            "per onboard sample however many times it was received: when it "
            "was taken (sampled_at), its source, how many times and when it "
            "was received, and its decoded fields."
        ),
        filename=step_5_pipeline.OUTPUT_FILENAME,
        time_column="sampled_at",
        has_packet_type=True,
    ),
    TableSpec(
        key="satellite_events_from_beacons",
        step="Step 6 -- Detect Satellite Events",
        description=(
            "OBC reboot / EPS reboot / uplinked-commands events detected "
            "from beacon counter drops, one row per event."
        ),
        filename=step_6_pipeline.OUTPUT_FILENAME,
        time_column="detected_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="satellite_files",
        step="Step 7 -- List Satellite Files",
        description=(
            "Every file known to be on the satellite, one row per path, from "
            "the directory listings, downlink headers, file maps and MPI "
            "analyses in the telecommand responses: its latest size and "
            "SHA-256, where it was seen, and whether the latest listing of "
            "its directory still has it."
        ),
        filename=step_7_pipeline.OUTPUT_FILENAME,
        time_column="last_seen_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="satellite_file_mentions",
        step="Step 7 -- List Satellite Files",
        description=(
            "One row per telecommand response naming a file on the "
            "satellite: which kind of response, the path as given, and the "
            "size/SHA-256/byte range it reported."
        ),
        filename=step_7_pipeline.MENTIONS_OUTPUT_FILENAME,
        time_column="seen_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="bulk_chunk_attributions",
        step="Step 8 -- Reassemble Downlinked Files",
        description=(
            "One row per bulk downlink packet: the file it was tied to (by "
            "its header or the beacons' path hash) and how, its downlink, "
            "and whether its bytes are part of that file's reassembly "
            "(`in_file`) -- what MPI data files are rebuilt from."
        ),
        filename=step_8_pipeline.CHUNK_ATTRIBUTIONS_OUTPUT_FILENAME,
        time_column="sent_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="file_downlink_time_periods",
        step="Step 8 -- Reassemble Downlinked Files",
        description=(
            "One row per time period a file was being downlinked: which file "
            "(tied by its header or the beacons' path hash), when, the offsets "
            "and bytes received, its header's fields, and why it was "
            "rejected, if it was."
        ),
        filename=step_8_pipeline.DOWNLINK_TIME_PERIODS_OUTPUT_FILENAME,
        time_column="started_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="downlinked_files",
        step="Step 8 -- Reassemble Downlinked Files",
        description=(
            "One row per file -- every one known to be on the satellite, "
            "downlinked or not: its listing and "
            "mention details, its `file_timestamp` (a camera image's capture "
            "time, an MPI recording's start or an ADCS file's last-modified "
            "time), and for a downlinked one its "
            "embedded camera `file_metadata` (JSON), its "
            "good/missing/conflicting byte counts, `completed_at` (when the last "
            "of its bytes first arrived), SHA-256 check against what "
            "the satellite reported, and the reassembled bytes themselves."
        ),
        filename=step_8_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME,
        time_column="last_downlinked_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="mpi_frames",
        step="Step 9 -- Extract MPI Frames",
        description=(
            "MPI telemetry frames recovered from bulk file downlinks, one row "
            "per frame, with a collection time interpolated between the "
            "file's onboard timestamps."
        ),
        filename=step_9_pipeline.OUTPUT_FILENAME,
        time_column="collected_at",
        has_packet_type=False,
        lineage_columns=("packet_ids",),
    ),
    TableSpec(
        key="mpi_frames_cleaned",
        step="Step 10 -- Clean MPI Frames",
        description=(
            "mpi_frames, plus each frame's pixels after each of simple_sat_ops' "
            "MPI cleaning steps (JSON arrays): pixels_clean_step_1 (the "
            "instrument's background subtraction undone), pixels_clean_step_2 "
            "(also detrended across the strip) and pixels_clean_step_3 (also "
            "a local, sliding background subtracted -- fully cleaned). "
            "pixels_clean_night_reference is the alternative cleaning, against "
            "a background measured in the dark instead of steps 2 and 3. "
            "pixels_clean_fixed_calibration is the same cleaning against a "
            "stored copy of that background, so needs no other recording. "
            "pixels_raw_levels_restored is raw counts with only the instrument's "
            "re-zeroing every 256 frames taken out, no background subtracted. "
            "moment_levels_restored_minus_median, moment_night_reference and "
            "moment_fixed_calibration are each frame's signal moment (the pixel "
            "index its cleaned values above their baseline centre on) for "
            "pixels_raw_levels_restored less each pixel's recording median, "
            "pixels_clean_night_reference and pixels_clean_fixed_calibration; "
            "signal_strength_* the same three's total DN above that baseline "
            "(0 with none, so no moment) -- filter weak frames' moments on it."
        ),
        filename=step_10_pipeline.OUTPUT_FILENAME,
        time_column="collected_at",
        has_packet_type=False,
        lineage_columns=("packet_ids",),
    ),
    TableSpec(
        key="mpi_collections",
        step="Step 11 -- Summarize MPI Collections",
        description=(
            "MPI collections, one row per recording: start/end time and "
            "duration (from the on-board analyze_mpi_data analysis when "
            "there is one), the analysis's file metadata and frame counts, "
            "the satellite's start/end position and lighting (SGP4, from the "
            "TLE history), and the frames received vs expected from the frame "
            "counters, with the largest gap, integration period(s) and MPI "
            "temperature range."
        ),
        filename=step_11_pipeline.COLLECTIONS_OUTPUT_FILENAME,
        time_column="collection_started_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="mpi_analyses",
        step="Step 11 -- Summarize MPI Collections",
        description=(
            "Every distinct analyze_mpi_data telecommand response (the "
            "satellite's own analysis of an MPI data file on board), one row "
            "per response: the file's name, size, SHA-256, frame counts, "
            "earliest/latest timestamps, strong signals at the threshold "
            "used, and the raw response."
        ),
        filename=step_11_pipeline.ANALYSES_OUTPUT_FILENAME,
        time_column="analysis_started_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="tx_outages",
        step="Step 12 -- Detect TX Outages",
        description=(
            "One row per estimated time the satellite stopped transmitting: "
            "its last good packet, last uncorrectable packet, first good "
            "packet after, the reliable stations' passes that missed it, and "
            "the first beacon after recovery (OBC/EPS uptime and reboot reasons)."
        ),
        filename=step_12_pipeline.OUTPUT_FILENAME,
        time_column="last_good_packet_at",
        has_packet_type=False,
    ),
    TableSpec(
        key="tle_history",
        step="Source step 1 -- Fetch TLE History",
        description=(
            "Every TLE Space-Track has published for the satellite (from the "
            "juliensimon/space-track-tle-history Hugging Face dataset), one "
            "row per TLE: its epoch and orbital elements."
        ),
        filename=source_step_1_pipeline.OUTPUT_FILENAME,
        time_column="epoch",
        has_packet_type=False,
    ),
    TableSpec(
        key="satnogs_schedule",
        step="Source step 2 -- Fetch SatNOGS Schedule",
        description=(
            "Every SatNOGS observation of the satellite scheduled over the "
            "next 3 days, one row per observation: its ground station and "
            "start/end."
        ),
        filename=source_step_2_pipeline.OUTPUT_FILENAME,
        time_column="start",
        has_packet_type=False,
    ),
    TableSpec(
        key="geomag_forecasts",
        step="Source step 3 -- Archive Geomagnetic Forecasts",
        description=(
            "Every GFZ Kp, Hp30 and Hp60 forecast run archived, one row per "
            "forecast interval per run: when the run was fetched, and the "
            "ensemble's min/median/max."
        ),
        filename=source_step_3_pipeline.OUTPUT_FILENAME,
        time_column="time",
        has_packet_type=False,
    ),
    TableSpec(
        key="kp_history",
        step="Source step 3 -- Archive Geomagnetic Forecasts",
        description=(
            "Observed GFZ Kp since a month before launch, one row per 3-hour "
            "interval: its start and Kp. Joined onto each file in downlinked_files."
        ),
        filename=source_step_3_pipeline.KP_HISTORY_FILENAME,
        time_column="time",
        has_packet_type=False,
    ),
)

ExportFormat = Literal["csv", "excel", "parquet", "sqlite", "duckdb"]
EXPORT_FORMATS: tuple[ExportFormat, ...] = (
    "csv",
    "excel",
    "parquet",
    "sqlite",
    "duckdb",
)

_MEDIA_TYPES: dict[ExportFormat, str] = {
    "csv": "text/csv",
    "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "parquet": "application/octet-stream",
    "sqlite": "application/vnd.sqlite3",
    "duckdb": "application/octet-stream",
}

# Excel chokes/crawls well before its actual 1,048,576-row-per-sheet limit;
# the other formats are cheap to write at any size we're likely to see, but
# still get a cap so a "select everything, no filter" click can't spend
# minutes materializing hundreds of millions of raw_packets rows in the
# server process. `build_export` checks this against the *filtered* row
# count, so narrowing the time range/packet-type filter is the way past it
# -- the raw, unfiltered download (see `export_raw.py`) is the other way,
# since it never loads rows into polars at all.
MAX_ROWS_EXCEL = 50_000
MAX_ROWS_OTHER = 1_000_000

_ROW_LIMITS: dict[ExportFormat, int] = {
    "csv": MAX_ROWS_OTHER,
    "parquet": MAX_ROWS_OTHER,
    "excel": MAX_ROWS_EXCEL,
    "sqlite": MAX_ROWS_OTHER,
    "duckdb": MAX_ROWS_OTHER,
}

# Applies to the final bytes actually being sent back (post-zip, if
# zipping) -- a belt-and-suspenders check alongside the row limits above,
# since a handful of very wide/text-heavy rows can still add up to a large
# payload well under the row cap. The raw, unfiltered download (see
# `export_raw.py`) has no such limit, since it streams a file straight off
# disk rather than materializing one in the server process.
MAX_OUTPUT_BYTES = 100 * 1024 * 1024  # 100 MiB


def _drop_all_null_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Drop every column that's entirely null -- a no-op on an empty
    (0-row) `df`, since "all null" is vacuously true for every column
    there and dropping them would just leave an empty table with no
    columns at all, which isn't useful to anyone.
    """
    if df.is_empty():
        return df
    null_counts = df.null_count().row(0, named=True)
    keep_columns = [name for name, count in null_counts.items() if count < df.height]
    return df.select(keep_columns)


def non_null_columns(
    spec: TableSpec, data_dir: Path, packet_types: Sequence[str] | None
) -> frozenset[str] | None:
    """The columns of `spec`'s table holding a value in at least one row --
    of one of `packet_types`, if given and `spec.has_packet_type`.

    A cheap stand-in for which columns `load_filtered_table`'s
    `drop_all_null_columns` would keep, for the DuckDB bootstrap SQL (which
    is regenerated on every filter change): it ignores the time filter, so
    it can be cached per file version rather than per filter set. Hence it
    may keep a column that the export would drop, but never the reverse.

    None (keep every column) if the table doesn't exist yet, or no rows
    match -- the export keeps every column of an empty table too.
    """
    path = data_dir / spec.filename
    if not path.exists():
        return None
    by_packet_type = _non_null_columns_by_packet_type(
        path,
        has_packet_type=spec.has_packet_type,
        skip_columns=spec.lineage_columns,
        version=_file_version(path),
    )
    if spec.has_packet_type and packet_types is not None:
        groups = [by_packet_type.get(t, frozenset[str]()) for t in packet_types]
    else:
        groups = list(by_packet_type.values())
    return frozenset[str]().union(*groups) or None


def _file_version(path: Path) -> tuple[tuple[str, int, int], ...]:
    """Changes whenever the pipeline rewrites `path` (a file, or a
    day-partitioned directory -- see `partitions`)."""
    if path.is_dir():
        return tuple(
            (partition, mtime_ns, size)
            for partition, (mtime_ns, size) in partitions.signatures(path).items()
        )
    stat = path.stat()
    return (("", stat.st_mtime_ns, stat.st_size),)


@functools.lru_cache(maxsize=2 * len(TABLE_SPECS))
def _non_null_columns_by_packet_type(
    path: Path,
    *,
    has_packet_type: bool,
    skip_columns: tuple[str, ...],
    version: tuple[tuple[str, int, int], ...],  # noqa: ARG001 -- only part of the cache key
) -> dict[str | None, frozenset[str]]:
    """Each packet type's columns holding a value in at least one of its
    rows (one None group for a table without `packet_type`). Reads every
    row, streamed -- hence `non_null_columns` caching it per file version.

    `skip_columns` (the huge lineage columns) aren't read, just counted as
    holding values: they're never all-null in practice.
    """
    lf = pl.scan_parquet(path)
    lf = lf.drop(skip_columns, strict=False)
    kept = frozenset(skip_columns)
    if has_packet_type:
        df = (
            lf.group_by("packet_type")
            .agg(pl.all().is_not_null().any())
            .collect(engine="streaming")
        )
        return {
            row.pop("packet_type"): kept
            | {"packet_type"}
            | {c for c, v in row.items() if v}
            for row in df.iter_rows(named=True)
        }
    df = lf.select(pl.all().is_not_null().any()).collect(engine="streaming")
    if df.is_empty():
        return {}
    return {None: kept | {c for c, v in df.row(0, named=True).items() if v}}


def load_filtered_table(  # noqa: PLR0913
    spec: TableSpec,
    data_dir: Path,
    *,
    start: datetime | None,
    end: datetime | None,
    packet_types: Sequence[str] | None,
    drop_all_null_columns: bool,
    include_lineage_columns: bool,
) -> pl.DataFrame:
    """Load `spec`'s parquet file (if the pipeline has produced it yet),
    with the time range and packet-type filters pushed down into the scan.

    `packet_types` is ignored for a table where `spec.has_packet_type` is
    False -- there's nothing to filter on. `spec.lineage_columns` are
    dropped (before loading, so they're never even read) unless
    `include_lineage_columns`. Returns an empty DataFrame (no rows, no
    columns) if the file doesn't exist yet.
    """
    path = data_dir / spec.filename
    if not path.exists():
        return pl.DataFrame()

    lf = pl.scan_parquet(path)
    if spec.time_column is not None:
        if start is not None:
            lf = lf.filter(pl.col(spec.time_column) >= start)
        if end is not None:
            lf = lf.filter(pl.col(spec.time_column) <= end)
    if spec.has_packet_type and packet_types:
        lf = lf.filter(pl.col("packet_type").is_in(list(packet_types)))
    if not include_lineage_columns and spec.lineage_columns:
        lf = lf.drop(spec.lineage_columns, strict=False)

    df = lf.collect()
    if drop_all_null_columns:
        df = _drop_all_null_columns(df)
    return df


@dataclass(frozen=True, slots=True)
class ExportResult:
    filename: str
    data: bytes
    media_type: str


_EXCEL_SHEET_NAME_INVALID_CHARS = re.compile(r"[\[\]:*?/\\]")
_EXCEL_MAX_SHEET_NAME_LEN = 31


def _excel_sheet_name(key: str) -> str:
    return _EXCEL_SHEET_NAME_INVALID_CHARS.sub("_", key)[:_EXCEL_MAX_SHEET_NAME_LEN]


def _binary_as_hex(df: pl.DataFrame) -> pl.DataFrame:
    """CSV and Excel can't hold raw bytes (e.g. `downlinked_files.data`)."""
    return df.with_columns(pl.col(pl.Binary).bin.encode("hex"))


def _write_csv_files(tables: Mapping[TableSpec, pl.DataFrame]) -> dict[str, bytes]:
    return {
        f"{spec.key}.csv": _binary_as_hex(df).write_csv().encode("utf-8")
        for spec, df in tables.items()
    }


def _write_parquet_files(tables: Mapping[TableSpec, pl.DataFrame]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for spec, df in tables.items():
        buf = io.BytesIO()
        df.write_parquet(buf)
        files[f"{spec.key}.parquet"] = buf.getvalue()
    return files


def _write_excel_file(tables: Mapping[TableSpec, pl.DataFrame]) -> dict[str, bytes]:
    buf = io.BytesIO()
    workbook = xlsxwriter.Workbook(buf, {"in_memory": True})
    for spec, df in tables.items():
        df_write = drop_timezones_for_excel(_binary_as_hex(df))
        df_write.write_excel(workbook=workbook, worksheet=_excel_sheet_name(spec.key))
    workbook.close()
    return {"export.xlsx": buf.getvalue()}


def _write_sqlite_file(tables: Mapping[TableSpec, pl.DataFrame]) -> dict[str, bytes]:
    with (
        tempfile.TemporaryDirectory() as tmp_dir,
        connect_duckdb() as con,
    ):
        db_path = Path(tmp_dir) / "export.sqlite"
        con.execute("INSTALL sqlite")
        con.execute("LOAD sqlite")
        con.execute(f"ATTACH '{db_path}' AS sq (TYPE SQLITE)")
        for spec, df in tables.items():
            view_name = f"_export_{spec.key}"
            con.register(view_name, df)
            con.execute(
                f'CREATE TABLE sq."{spec.key}" AS SELECT * FROM {view_name}'  # noqa: S608
            )
        con.execute("DETACH sq")
        return {"export.sqlite": db_path.read_bytes()}


def _write_duckdb_file(tables: Mapping[TableSpec, pl.DataFrame]) -> dict[str, bytes]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "export.duckdb"
        with connect_duckdb(db_path) as con:
            for spec, df in tables.items():
                view_name = f"_export_{spec.key}"
                con.register(view_name, df)
                con.execute(
                    f'CREATE TABLE "{spec.key}" AS SELECT * FROM {view_name}'  # noqa: S608
                )
            con.close()  # flush to disk before reading the file back below
        return {"export.duckdb": db_path.read_bytes()}


def _zip_files(files: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for filename, data in files.items():
            zf.writestr(filename, data)
    return buf.getvalue()


def build_export(  # noqa: C901
    tables: Mapping[TableSpec, pl.DataFrame],
    *,
    export_format: ExportFormat,
    zip_output: bool,
) -> ExportResult:
    """Write `tables` out as `export_format`, and package the result.

    csv/parquet produce one file per table; excel/sqlite/duckdb are
    multi-table containers, so every table lands in a single file
    regardless. `zip_output` zips whatever comes out of that into one
    `export.zip`.

    Raises:
        ValueError: if `tables` is empty, if the combined row count exceeds
            `MAX_ROWS_EXCEL`/`MAX_ROWS_OTHER` for `export_format`, if the
            resulting file(s) exceed `MAX_OUTPUT_BYTES`, or if csv/parquet
            produced more than one file and `zip_output` is False -- there's
            no way to hand back more than one file from a single download
            otherwise.
    """
    if not tables:
        msg = "No tables selected."
        raise ValueError(msg)

    total_rows = sum(df.height for df in tables.values())
    row_limit = _ROW_LIMITS[export_format]
    if total_rows > row_limit:
        msg = (
            f"{total_rows:,} selected rows exceeds the {row_limit:,}-row "
            f"limit for {export_format} exports -- narrow the time range "
            "or packet-type filter, or use the raw unfiltered download "
            "instead (see export_raw.py), which never loads rows into "
            "polars at all."
        )
        raise ValueError(msg)

    if export_format == "csv":
        files = _write_csv_files(tables)
    elif export_format == "parquet":
        files = _write_parquet_files(tables)
    elif export_format == "excel":
        files = _write_excel_file(tables)
    elif export_format == "sqlite":
        files = _write_sqlite_file(tables)
    elif export_format == "duckdb":
        files = _write_duckdb_file(tables)
    else:
        assert_never(export_format)

    if len(files) > 1 and not zip_output:
        msg = (
            f"Exporting {len(files)} tables as {export_format} produces one "
            'file per table -- check "Zip output" to download them together.'
        )
        raise ValueError(msg)

    if zip_output:
        data = _zip_files(files)
        if len(data) > MAX_OUTPUT_BYTES:
            msg = (
                f"Even zipped, the export is {len(data):,} bytes, over the "
                f"{MAX_OUTPUT_BYTES:,}-byte limit -- narrow the time range "
                "or packet-type filter."
            )
            raise ValueError(msg)
        return ExportResult(
            filename="export.zip", data=data, media_type="application/zip"
        )

    ((filename, data),) = files.items()
    if len(data) > MAX_OUTPUT_BYTES:
        msg = (
            f"The export is {len(data):,} bytes, over the "
            f'{MAX_OUTPUT_BYTES:,}-byte limit -- check "Zip output" to '
            "compress it, or narrow the time range/packet-type filter."
        )
        raise ValueError(msg)
    return ExportResult(
        filename=filename, data=data, media_type=_MEDIA_TYPES[export_format]
    )


def export_selected_tables(  # noqa: PLR0913
    specs: Sequence[TableSpec],
    data_dir: Path,
    *,
    start: datetime | None,
    end: datetime | None,
    packet_types: Sequence[str] | None,
    drop_all_null_columns: bool,
    include_lineage_columns: bool,
    export_format: ExportFormat,
    zip_output: bool,
) -> ExportResult:
    """Load + filter every table in `specs`, then package them per
    `export_format` -- see `load_filtered_table` and `build_export`.
    """
    tables = {
        spec: load_filtered_table(
            spec,
            data_dir,
            start=start,
            end=end,
            packet_types=packet_types,
            drop_all_null_columns=drop_all_null_columns,
            include_lineage_columns=include_lineage_columns,
        )
        for spec in specs
    }
    return build_export(tables, export_format=export_format, zip_output=zip_output)
