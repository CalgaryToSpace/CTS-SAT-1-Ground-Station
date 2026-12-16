"""Step 4: detect satellite events (reboots, uplinks) from beacon counters.

Every beacon (`BEACON_BASIC`, `BEACON_EXTENDED`, and `BEACON_EXTENDED_V5PLUS`
all carry the same fixed timing fields, so both are considered together, sorted by the
satellite's own onboard clock) carries a handful of counters that only ever
count up while the satellite keeps running, and reset to (near) zero the
instant something happens:

  - `uptime_sec`: the OBC's own uptime -- resets on an OBC reboot.
  - `eps_uptime_sec`: the EPS's uptime -- resets on an EPS reboot/reset.
  - `duration_since_last_uplink_ms`: time since the last received uplink --
    resets whenever a new uplink command comes in.

The first beacon where one of these counters is lower than the previous
beacon's is the first beacon received *after* that event -- the event
itself happened `counter value` before that beacon's own timestamp. This
step finds every such drop across the whole beacon history and stacks the
three kinds of event into one unpivoted table, one row per detected event,
each carrying the OBC/EPS reboot-reason fields as reported by the
detecting beacon.

Ordering/timestamps are based on `unix_epoch_time_ms` (the satellite's own
onboard-clock timestamp, carried in every beacon), not `received_at`:
`received_at` is step 2's *best guess* at when a packet was actually
received -- some decoders (e.g. gr_satellites_pdu) can't localize a frame
within its observation at all and just report the observation's end time
for every single frame, which can put same-observation beacons in the
wrong relative order and produce false "drops" that never happened. A
beacon's own clock has no such ambiguity, so it's used both to order
beacons and to compute `estimated_event_at`. Beacons with an unset/invalid
`unix_epoch_time_ms` (not yet time-synced -- see
`cts1_decode_satnogs_packets.MAX_VALID_EPOCH_MS`) are excluded, same as
`utc_time` being null for them.

Only beacons with a confirmed-valid CSP CRC (`csp_crc_valid`) are
considered: step 2 dedupes by content but doesn't itself require a valid
CRC (unlike step 1's raw_packets filter, which only requires
`rs_correctable`), so a bit-flipped beacon that still happens to decode
into *some* fixed-size struct can carry near-random counter values --
without this filter, that garbage is indistinguishable from a genuine
reset and floods the output with false events.

Sorting by the satellite's own clock has one more failure mode: a small
time-sync correction (the OBC nudging its clock back a few seconds/minutes
to stay aligned with ground truth) can locally reorder two beacons whose
`unix_epoch_time_ms` are close together, so `.shift(1)` no longer points at
the actual previous beacon -- producing a "drop" between two beacons that
were never really adjacent, with a nonsense `detected_at`/`estimated_event_at`
(e.g. a reboot that looks like it happened days ago). A genuine reset drops
its counter by far more than a resync ever nudges the clock, so a candidate
drop is only trusted as real if *either* the counter fell by more than
`RESYNC_TOLERANCE` or the beacons are more than `RESYNC_TOLERANCE` apart in
their own reported time -- when both are small, it's a resync artifact, not
an event.

Like steps 2 and 3, this is parquet-in-parquet-out: no database involved,
and cheap enough to reprocess from scratch on every run.
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_DATA_DIR",
    "EVENT_TYPE_ENUM",
    "OUTPUT_FILENAME",
    "RESYNC_TOLERANCE",
    "compute_satellite_events",
    "run",
]

from datetime import timedelta
from typing import TYPE_CHECKING, NamedTuple

import polars as pl
from loguru import logger

from cts1_mo_tools.cts1_decode_satnogs_packets import (
    BEACON_PACKET_TYPES,
    MAX_VALID_EPOCH_MS,
    PACKET_TYPE_ENUM,
)
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)
from cts1_mo_tools.plural import plural

if TYPE_CHECKING:
    from pathlib import Path

DEFAULT_DATA_DIR = step_3_pipeline.DEFAULT_DATA_DIR
OUTPUT_FILENAME = "satellite_events_from_beacons.parquet"


class _EventSpec(NamedTuple):
    counter_column: str
    event_type: str
    ms_per_unit: float  # multiply the raw counter by this to get milliseconds


# The three counters that only ever count up until the event that resets
# them -- see the module docstring.
EVENT_SPECS: tuple[_EventSpec, ...] = (
    _EventSpec("uptime_sec", "OBC Reboot", 1000.0),
    _EventSpec("eps_uptime_sec", "EPS Reboot", 1000.0),
    _EventSpec("duration_since_last_uplink_ms", "Uplinked Commands", 1.0),
)
EVENT_TYPE_ENUM = pl.Enum([spec.event_type for spec in EVENT_SPECS])

# A candidate counter drop is only trusted as a genuine event if the drop
# itself or the beacon-to-beacon time gap exceeds this -- see the module
# docstring's discussion of clock-resync false positives.
RESYNC_TOLERANCE = timedelta(minutes=3)
_RESYNC_TOLERANCE_MS = RESYNC_TOLERANCE / timedelta(milliseconds=1)

# The output schema, in column order -- also what an empty result (no
# beacons decoded yet) is built with, so downstream readers always see the
# same columns regardless of how much history exists.
_OUTPUT_SCHEMA = {
    "event_type": EVENT_TYPE_ENUM,
    "detected_at": pl.Datetime("us", "UTC"),
    "estimated_event_at": pl.Datetime("us", "UTC"),
    "time_since_event_when_detected_ms": pl.Int64,
    "detecting_packet_type": PACKET_TYPE_ENUM,
    "obc_reboot_reason": pl.String,
    "eps_reboot_reason": pl.String,
}


def _events_for_counter(beacons: pl.LazyFrame, spec: _EventSpec) -> pl.LazyFrame:
    """Every row of `beacons` where `spec.counter_column` is lower than the
    immediately preceding beacon's -- the first beacon after a `spec.event_type`
    event, per the module docstring. `beacons` must already be sorted by
    `beacon_utc_time`.

    Excludes drops explainable by a clock-resync reordering artifact: both
    the counter drop itself and the beacon-to-beacon `beacon_utc_time` gap
    fall within `RESYNC_TOLERANCE` -- see the module docstring.
    """
    counter = pl.col(spec.counter_column)
    previous = counter.shift(1)
    previous_time = pl.col("beacon_utc_time").shift(1)

    counter_drop_ms = (previous - counter) * spec.ms_per_unit
    time_gap_ms = (
        (pl.col("beacon_utc_time") - previous_time).dt.total_milliseconds().abs()
    )
    is_resync_artifact = (counter_drop_ms <= _RESYNC_TOLERANCE_MS) & (
        time_gap_ms <= _RESYNC_TOLERANCE_MS
    )

    dropped = beacons.filter(
        counter.is_not_null()
        & previous.is_not_null()
        & (counter < previous)
        & ~is_resync_artifact
    )

    time_since_event_ms = (counter * spec.ms_per_unit).round(0).cast(pl.Int64)
    return dropped.select(
        event_type=pl.lit(spec.event_type, dtype=EVENT_TYPE_ENUM),
        detected_at=pl.col("beacon_utc_time"),
        estimated_event_at=(
            pl.col("beacon_utc_time") - pl.duration(milliseconds=time_since_event_ms)
        ),
        time_since_event_when_detected_ms=time_since_event_ms,
        detecting_packet_type=pl.col("packet_type").cast(PACKET_TYPE_ENUM),
        obc_reboot_reason=pl.col("reboot_reason"),
        eps_reboot_reason=pl.col("eps_reset_cause"),
    )


def _compute_events_lazy(lf: pl.LazyFrame) -> pl.LazyFrame:
    """The sort/diff/filter query plan itself, kept lazy end-to-end so
    polars can fuse the filter -> derive-timestamp -> sort -> shift ->
    filter chain (run three times over, once per counter) into one
    optimized pass instead of materializing between each step.
    """
    beacons = (
        lf.filter(
            pl.col("packet_type").is_in(BEACON_PACKET_TYPES)
            & pl.col("csp_crc_valid")
            & pl.col("unix_epoch_time_ms").is_not_null()
            & (pl.col("unix_epoch_time_ms") > 0)
            & (pl.col("unix_epoch_time_ms") <= MAX_VALID_EPOCH_MS)
        )
        .with_columns(
            beacon_utc_time=pl.from_epoch(
                "unix_epoch_time_ms", time_unit="ms"
            ).dt.replace_time_zone("UTC")
        )
        .sort("beacon_utc_time")
    )

    events = pl.concat(
        [_events_for_counter(beacons, spec) for spec in EVENT_SPECS],
        how="vertical_relaxed",
    )
    return events.sort("detected_at", descending=True)


def compute_satellite_events(decoded_packets: pl.DataFrame) -> pl.DataFrame:
    """Pure computation: `everything_decoded` -> one row per detected event.

    Args:
        decoded_packets: `everything_decoded.parquet`, as written by step 3.

    Returns:
        One row per detected OBC reboot / EPS reboot / uplinked-commands
        event, newest first -- see the module docstring for the detection
        rule and `_OUTPUT_SCHEMA` for the columns.
    """
    if decoded_packets.is_empty():
        return pl.DataFrame(schema=_OUTPUT_SCHEMA)

    result = _compute_events_lazy(decoded_packets.lazy()).collect()
    return result if result.height else pl.DataFrame(schema=_OUTPUT_SCHEMA)


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    """Write `df` to `path` via a temp file + rename, so a crash mid-write
    can't leave a truncated/corrupt parquet file at `path`.
    """
    tmp_path = path.with_suffix(".tmp")
    df.write_parquet(tmp_path)
    tmp_path.replace(path)


def run(*, data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Recompute `satellite_events_from_beacons.parquet` from step 3's output.

    Reads `everything_decoded.parquet` from `data_dir` (where step 3
    writes it) and writes the result back into the same directory --
    parquet-in-parquet-out, no database involved. The read itself is a lazy
    scan, so the whole filter/sort/diff computation runs as one query plan
    straight off disk rather than materializing the full table first.
    """
    decoded_path = data_dir / step_3_pipeline.OUTPUT_FILENAME
    if not decoded_path.exists():
        msg = f"{decoded_path} not found -- run step_3 first."
        raise FileNotFoundError(msg)

    logger.info(f"Reading {decoded_path}")
    result_df = _compute_events_lazy(pl.scan_parquet(decoded_path)).collect()
    if not result_df.height:
        result_df = pl.DataFrame(schema=_OUTPUT_SCHEMA)

    out_path = data_dir / OUTPUT_FILENAME
    _write_parquet_atomic(result_df, out_path)

    counts = result_df["event_type"].value_counts().sort("event_type")
    logger.info(
        f"Done. {plural(result_df.height, 'event')} written to {out_path}: "
        + ", ".join(f"{row['event_type']}={row['count']}" for row in counts.to_dicts())
    )
