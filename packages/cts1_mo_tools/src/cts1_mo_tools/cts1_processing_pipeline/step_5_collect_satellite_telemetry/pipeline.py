"""Step 5: collect the satellite's telemetry, one row per onboard sample.

`everything_decoded` (step 3) has one row per *transmission*, and the
satellite sends the same sample many times over: a stored beacon is replayed,
and a GNSS sample is downlinked again from its ring buffer (over half of them
are repeats). Step 2 keeps those apart, being separate transmissions. This
step keeps each sample once, from three `source`s:

  - `beacon`: one row per onboard time, keeping a live copy over a stored one
    (see `common.dedupe_by_beacon_time`).
  - `gnss`: one row per distinct BESTXYZB log. Compared by the log's bytes
    alone, as the downlink counter differs in every downlink, and the same
    log can turn up at several ring positions.
  - `filesystem_stats`: one row per `fs_get_filesystem_stats_json` response
    (step 4). These are sparse, and deliberately not filled forward onto the
    other rows: an as-of join on `sampled_at` does that where it's wanted.

`sampled_at` is when the sample was taken, not received: a beacon's onboard
time, or a GNSS log's own time (null if the receiver didn't know it). For
filesystem stats, it's when the response was sent, by the satellite's clock if
step 2 could tell (else when it was received). `tcmd_sent_at` won't do: a
scheduled telecommand can run hours after it.

Only packets with a valid CSP CRC count, so a corrupted copy can't pass for
another sample. Every other column is null on the sources that don't have it.
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_DATA_DIR",
    "OUTPUT_FILENAME",
    "compute_satellite_telemetry",
    "run",
]

from typing import TYPE_CHECKING

import polars as pl
from loguru import logger

from cts1_mo_tools.cts1_decode_satnogs_packets import (
    BEACON_PACKET_TYPES,
    CSP_CRC32C_SIZE,
    CSP_HEADER_SIZE,
    GNSS_DOWNLINK_HEADER_SIZE,
    MAX_VALID_EPOCH_MS,
    PACKET_TYPE_ENUM,
)
from cts1_mo_tools.cts1_processing_pipeline.common import dedupe_by_beacon_time
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets.schema import (
    DECODED_SCHEMA,
)
from cts1_mo_tools.cts1_processing_pipeline.step_4_reassemble_tcmd_responses import (
    pipeline as step_4_pipeline,
)

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_DATA_DIR = step_3_pipeline.DEFAULT_DATA_DIR
OUTPUT_FILENAME = "satellite_telemetry.parquet"

_UTC_DATETIME = pl.Datetime("us", "UTC")

_LEADING_SCHEMA = {
    "sampled_at": _UTC_DATETIME,
    "source": pl.Enum(["beacon", "gnss", "filesystem_stats"]),
    "packet_type": PACKET_TYPE_ENUM,
    # How many times the sample was transmitted and received, and when.
    "receive_count": pl.Int64,
    "first_received_at": _UTC_DATETIME,
    "last_received_at": _UTC_DATETIME,
    # The `everything_decoded` packet the row's values are from.
    "packet_id": pl.String,
}
_FILESYSTEM_SCHEMA = {
    "fs_used_percent": pl.Float64,
    "fs_used_size_bytes": pl.Int64,
    "fs_total_size_bytes": pl.Int64,
}
# Step 3's columns that aren't telemetry, vary per downlink of a sample, or
# that `sampled_at` replaces.
_DROPPED_PREFIXES = ("tcmd_", "bulk_file_", "bulk_data_")
_DROPPED_COLUMNS = {
    "packet_type",  # In `_LEADING_SCHEMA`.
    "general_message",
    "csp_header_hex",
    "log_message",
    "data_hex",
    "unix_epoch_time_ms",
    "utc_time",
    "gnss_solution_utc_time",
    "gnss_downlink_seq_num",
    "gnss_ring_position",
}
_TELEMETRY_SCHEMA = {
    name: dtype
    for name, dtype in DECODED_SCHEMA.items()
    if name not in _DROPPED_COLUMNS and not name.startswith(_DROPPED_PREFIXES)
}
_OUTPUT_SCHEMA = pl.Schema(_LEADING_SCHEMA | _TELEMETRY_SCHEMA | _FILESYSTEM_SCHEMA)


def _distinct_samples(
    packets: pl.LazyFrame, *, source: str, key: pl.Expr, sampled_at: pl.Expr
) -> pl.LazyFrame:
    """One row per distinct `key` of `packets`."""
    received_at = pl.col("received_at")
    keyed = packets.with_columns(_key=key).with_columns(
        source=pl.lit(source),
        sampled_at=sampled_at,
        receive_count=pl.len().over("_key"),
        first_received_at=received_at.min().over("_key"),
        last_received_at=received_at.max().over("_key"),
    )
    return dedupe_by_beacon_time(keyed, "_key").select(
        pl.col(name).cast(dtype)
        for name, dtype in (_LEADING_SCHEMA | _TELEMETRY_SCHEMA).items()
    )


def _filesystem_stats(
    packets: pl.LazyFrame, tcmd_responses: pl.LazyFrame
) -> pl.LazyFrame:
    """One row per filesystem stats response in `tcmd_responses`."""
    text = pl.col("tcmd_response_text")
    packet_ids = pl.col("packet_ids").str.json_decode(pl.List(pl.String))
    # An incomplete response has "?"s in it, possibly for digits.
    responses = tcmd_responses.filter(
        pl.col("is_complete") & text.str.starts_with('{"fs_used_size_bytes":')
    ).select(
        "first_received_at",
        "last_received_at",
        source=pl.lit("filesystem_stats"),
        packet_type=pl.lit("TCMD_RESPONSE"),
        receive_count=packet_ids.list.len() // pl.col("part_count"),
        packet_id=packet_ids.list.first(),
        fs_used_percent=text.str.json_path_match("$.used_percent"),
        fs_used_size_bytes=text.str.json_path_match("$.fs_used_size_bytes"),
        fs_total_size_bytes=text.str.json_path_match("$.fs_total_size_bytes"),
    )
    return (
        responses.join(
            packets.select("packet_id", "transmitted_at_sat_clock"),
            on="packet_id",
            how="left",
        )
        .with_columns(
            sampled_at=pl.coalesce("transmitted_at_sat_clock", "first_received_at")
        )
        .select(
            pl.col(name).cast(dtype, strict=False)
            for name, dtype in (_LEADING_SCHEMA | _FILESYSTEM_SCHEMA).items()
        )
    )


def compute_satellite_telemetry(
    decoded_packets: pl.LazyFrame, tcmd_responses: pl.LazyFrame
) -> pl.DataFrame:
    """One row per onboard sample, newest first (those with no known time
    last) -- see the module docstring.

    Args:
        decoded_packets: `everything_decoded` (step 3).
        tcmd_responses: `reassembled_tcmd_responses` (step 4).
    """
    valid = decoded_packets.filter(pl.col("csp_crc_valid"))
    epoch_ms = pl.col("unix_epoch_time_ms")
    beacons = _distinct_samples(
        valid.filter(pl.col("packet_type").is_in(BEACON_PACKET_TYPES)),
        source="beacon",
        key=epoch_ms,
        sampled_at=pl.from_epoch(
            pl.when(epoch_ms.is_between(1, MAX_VALID_EPOCH_MS)).then(epoch_ms),
            time_unit="ms",
        ).dt.replace_time_zone("UTC"),
    )
    gnss = _distinct_samples(
        valid.filter(pl.col("packet_type") == "GNSS_BESTXYZB_SAMPLE"),
        source="gnss",
        key=(
            pl.col("data_hex")
            .str.head(-2 * CSP_CRC32C_SIZE)
            .str.slice(2 * (CSP_HEADER_SIZE + GNSS_DOWNLINK_HEADER_SIZE))
        ),
        sampled_at=pl.col("gnss_solution_utc_time").str.to_datetime(
            "%Y-%m-%dT%H:%M:%S%.f%:z", time_unit="us", time_zone="UTC", strict=False
        ),
    )
    return (
        pl.concat(
            [beacons, gnss, _filesystem_stats(decoded_packets, tcmd_responses)],
            how="diagonal",
        )
        .select(_OUTPUT_SCHEMA.names())
        .sort("sampled_at", descending=True, nulls_last=True)
        .collect()
    )


def run(*, data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Recompute `satellite_telemetry.parquet` from steps 3 and 4's outputs in
    `data_dir`."""
    decoded_path = data_dir / step_3_pipeline.OUTPUT_FILENAME
    responses_path = data_dir / step_4_pipeline.OUTPUT_FILENAME
    for path in (decoded_path, responses_path):
        if not path.exists():
            msg = f"{path} not found -- run steps 3 and 4 first."
            raise FileNotFoundError(msg)

    result = compute_satellite_telemetry(
        pl.scan_parquet(decoded_path), pl.scan_parquet(responses_path)
    )
    out_path = data_dir / OUTPUT_FILENAME
    tmp_path = out_path.with_suffix(".tmp")
    result.write_parquet(tmp_path)
    tmp_path.replace(out_path)
    counts = result["source"].value_counts().sort("source")
    logger.info(
        f"Done. {result.height:,} distinct samples written to {out_path}: "
        + ", ".join(f"{row['source']}={row['count']:,}" for row in counts.to_dicts())
    )
