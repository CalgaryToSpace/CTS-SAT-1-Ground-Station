"""Step 2: deduplicate packets across decoders/observations.

`raw_packets` (see step 1) has one row per *decode*: the same physical
transmission commonly shows up several times over -- once per decoder that
managed to decode it (sso_rx_replay / gr_satellites_pdu /
gr_satellites_kiss / satnogs_client_live_data), and again per SatNOGS ground
station that happened to record the same overpass. This step collapses
those into one row per *distinct received packet*, each carrying a single
best-guess `received_at` and JSON columns tracing back to every
observation/decoder that contributed to it.

Before any of the trust/merge logic below, every row is filtered to
`rs_correctable` (RS-uncorrectable frames are dropped) and a `data_hex` that
starts with CTS-SAT-1's own CSP header (`CTS1_CSP_HEADER_HEX`), so noise
from other satellites/garbage decodes never enters the clustering step.

Trust model:
  - `askew_demod_from_file` and `sso_rx_replay` (in that trust order -- see
    `BASELINE_DECODERS`) are the most trustworthy decoders in both content
    and timing (each reports a within-file offset resolved against the
    observation's own start time). Their packets form the baseline: two
    baseline-decoder decodes of the same content are merged if their
    recordings put them within `TRANSMIT_DEDUPE_TOLERANCE` of each other by
    the satellite's clock (see `transmitted_at_sat_clock` below) -- several
    SatNOGS ground stations commonly catch the same overpass, their clocks
    often tens of seconds apart, and the same content is often sent again
    seconds later (a file downlinked twice). A decode from a recording with
    no clock anchors joins the same content's nearest packet received within
    `BASELINE_DEDUPE_TOLERANCE`, else others like it within that. When a
    merged baseline cluster has an `askew_demod_from_file` decode, its
    timestamp wins as the cluster's `received_at`; otherwise the earliest
    `sso_rx_replay` decode is used.
  - Every other decoder is treated as far less trustworthy on timing (some,
    like gr_satellites_pdu, can't localize a frame within its observation at
    all and just report the observation's end time). A same-content packet
    from another decoder is merged into a baseline packet if it falls
    within `OTHER_DECODER_TOLERANCE` of that baseline packet, or if its own
    observation's window overlaps the observation window(s) the baseline
    packet was seen in.
  - Content with no baseline-decoder decode anywhere is still worth keeping
    (a decoder-exclusive packet isn't nothing), so it's clustered against
    itself using the same wide, low-trust tolerance and reported with its
    earliest contributing decode as a best-effort `received_at`.

`transmitted_at_sat_clock` is separate from all of that: it's when the packet
was sent according to the satellite's clock, interpolated within each
recording between the timestamps in log messages and live beacons, its
"anchors" (see `sat_clock`). It's the median over the recordings that caught
the packet, and null if none of those had both a baseline decode of it and a
usable anchor.

Unlike step 1 -- which appends to a DuckDB database as its source of truth,
since it's cheap to run incrementally against new SatNOGS observations --
this step and every step after it are parquet-in-parquet-out: it reads
`raw_packets.parquet`/`raw_observations.parquet` (as exported by step 1)
and writes `distinct_packets_over_time.parquet` straight back out, no
database involved.

Both are day-partitioned directories (see `partitions`). A full run
reprocesses everything; an incremental one (`run(incremental=True)`, every
daemon run after its first) only the packets whose raw decodes could have
changed: no distinct packet ever spans two contents, so every distinct
packet whose content appears in a raw partition that changed since the last run
is recomputed -- from all of that content's decodes, whatever their partition --
and every other one is left as it was. As `transmitted_at_sat_clock` also
depends on a recording's anchors, so is every packet of a recording with an
anchor in a changed partition (one can straddle two partitions), and recomputing a
packet reads the anchors of every recording it's in. The result is the same
as a full run's (as long as `raw_packets` is only ever appended to, which step
1 guarantees, and `raw_observations` windows don't change after the fact).
"""

__all__ = [
    "DEFAULT_DATA_DIR",
    "OUTPUT_FILENAME",
    "compute_distinct_packets",
    "run",
]

from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import polars as pl
import polars_hash
from loguru import logger

from cts1_mo_tools.cts1_decode_satnogs_packets import CSP_CRC32C_SIZE, CSP_HEADER_SIZE
from cts1_mo_tools.cts1_processing_pipeline import partitions
from cts1_mo_tools.cts1_processing_pipeline.step_1_download_and_demodulate import (
    pipeline as step_1_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_2_deduplicate_packets import (
    sat_clock,
)
from cts1_mo_tools.plural import plural

DEFAULT_DATA_DIR = step_1_pipeline.DEFAULT_DATA_DIR
OUTPUT_FILENAME = "distinct_packets_over_time.parquet"

ASKEW_DECODER = "askew_demod_from_file"
SSO_DECODER = "sso_rx_replay"
DEMOD_DECODER = "satnogs_client_live_data"

# Both have trustworthy within-file timing, so both anchor the baseline
# clustering below -- in this trust order (highest first) for picking a
# cluster's authoritative received_at/decoders when both are present.
BASELINE_DECODERS = (ASKEW_DECODER, SSO_DECODER)

# Only a baseline decoder can be a cluster's `received_at_source`; a leftover
# cluster's is "estimated" instead -- see `_aggregate_clusters`. In trust
# order, highest first.
RECEIVED_AT_SOURCE_ENUM = pl.Enum([*BASELINE_DECODERS, "estimated"])
CSP_CRC_SOURCE_ENUM = pl.Enum(["computed", "decoded"])

# CTS-SAT-1's CSP header, as the leading bytes of every genuine `data_hex`.
CTS1_CSP_HEADER_HEX = "c2a28a00"

# Multiple ground stations recording the same overpass are all assumed
# time-synced to within about a minute of real time.
BASELINE_DEDUPE_TOLERANCE = timedelta(minutes=1)

# Two baseline decodes of the same content are one transmission if their
# recordings put it within this of each other by the satellite's clock
# (`sat_clock`). Across ground stations, one transmission's estimates agree
# to within 2 s 99% of the time (by `received_at`, only to within 133 s),
# while a repeat of the same content -- a file downlinked again, the same
# JPEG header in two images -- is sent 20 s or more later. Decodes from a
# recording with no estimate fall back to `BASELINE_DEDUPE_TOLERANCE`.
TRANSMIT_DEDUPE_TOLERANCE = timedelta(seconds=10)

# Everything else gets a much wider berth, since e.g. gr_satellites_pdu
# reports the observation's end time for every single frame.
OTHER_DECODER_TOLERANCE = timedelta(minutes=15)

_RAW_FIELDS: Sequence[str] = (
    "observation_id",
    "decoder",
    "received_at",
    "time_in_file_ms",
    "data_hex",
    "data_length_bytes",
    "rssi_db",
    "rs_corrected_error_count",
    "rs_correctable",
    "csp_crc_valid",
)

_SOURCE_FIELDS: Sequence[str] = (
    "observation_id",
    "decoder",
    "time_in_file_ms",
    "rssi_db",
    "rs_corrected_error_count",
    "csp_crc_valid",
    "csp_crc_source",
)


def _complete_missing_crc(packets: pl.LazyFrame) -> pl.LazyFrame:
    """satnogs_client_live_data sometimes reports a packet with its trailing CSP
    CRC-32C already stripped and sometimes doesn't -- there's no way to tell
    from SatNOGS's API alone which case a given packet is. Any row from that
    decoder whose `data_hex` doesn't already carry a valid CRC (per step 1's
    `csp_crc_valid`) is treated as the "missing" case: a CRC-32C is computed
    over its bytes and appended, completing it into the same full packet
    another decoder that *did* keep the CRC would report for the identical
    transmission. That's what makes the content-based grouping below able to
    match them up at all -- two decoders' bytes-for-bytes-identical payloads
    always produce the same computed CRC.

    Adds `csp_crc_source`: "decoded" for a CRC that was already there and
    verified as-is, "computed" for one synthesized here (i.e. not
    independently confirmed by the satellite -- just internally consistent
    by construction).
    """
    needs_crc = (pl.col("decoder") == pl.lit(DEMOD_DECODER)) & pl.col(
        "csp_crc_valid"
    ).fill_null(value=False).not_()

    incomplete = (
        packets.filter(needs_crc)
        .with_columns(
            temp_data_binary=pl.col("data_hex").str.decode("hex"),
        )
        .with_columns(
            data_hex=(
                pl.col("data_hex")
                # Add on the computed CRC32.
                + polars_hash.col("temp_data_binary")
                .nchash.crc32c(return_binary=True, byte_order="big")
                .bin.encode("hex")
            ),
            data_length_bytes=pl.col("data_length_bytes") + CSP_CRC32C_SIZE,
            csp_crc_valid=(
                # True by construction.
                pl.lit(value=True, dtype=pl.Boolean)
            ),
            csp_crc_source=pl.lit("computed", dtype=CSP_CRC_SOURCE_ENUM),
        )
        .drop("temp_data_binary")
    )
    complete = packets.filter(~needs_crc).with_columns(
        csp_crc_source=pl.lit("decoded", dtype=CSP_CRC_SOURCE_ENUM)
    )
    return pl.concat([complete, incomplete], how="vertical_relaxed")


def _prepare_rows(packets: pl.LazyFrame, observations: pl.LazyFrame) -> pl.LazyFrame:
    """Filter out noise, complete missing CRCs, and attach everything the
    clustering below keys on.

    Adds, per decode:
      - `_row_id`: a stable row key, so the clustering can work on narrow
        key-only frames and join its verdict back onto the full rows once.
      - `_data`: `data_hex` parsed to raw bytes (half the size, and
        hex-case-insensitive); `data_hex` itself is dropped until
        `_finalize` re-encodes it once per distinct packet. A value that
        isn't valid hex raises: every step 1 decoder hex-encodes bytes, so
        that means step 1 is broken, not radio noise.
      - `_content_id`: a dense integer stand-in for `_data` (an exact rank,
        not a hash, so distinct contents can never collide). Every sort,
        window, join and group-by below keys on content, and packets run to
        hundreds of bytes -- comparing those millions of times over is most
        of the cost if done on the bytes themselves.
      - `_trust_rank`: position in `BASELINE_DECODERS` (null for others).
      - `_source`: one full per-decode trace record, already JSON-encoded.
    """
    observations = observations.select(
        observation_id=pl.col("id"),
        obs_start=pl.col("start").dt.replace_time_zone("UTC"),
        obs_end=pl.col("end").dt.replace_time_zone("UTC"),
    )
    packets = packets.select(_RAW_FIELDS).filter(
        pl.col("data_hex").is_not_null()
        & (pl.col("data_hex") != "")
        & pl.col("rs_correctable")
    )
    return (
        _complete_missing_crc(packets)
        .with_columns(_data=pl.col("data_hex").str.decode("hex"))
        .drop("data_hex")
        .filter(pl.col("_data").bin.starts_with(bytes.fromhex(CTS1_CSP_HEADER_HEX)))
        .join(observations, on="observation_id", how="left")
        .with_row_index("_row_id")
        .with_columns(
            _content_id=pl.col("_data").rank("dense").cast(pl.UInt32),
            _trust_rank=pl.col("decoder").replace_strict(
                {decoder: rank for rank, decoder in enumerate(BASELINE_DECODERS)},
                default=None,
                return_dtype=pl.UInt32,
            ),
        )
    )


def _cluster_by_content_and_time(
    df: pl.LazyFrame, *, tolerance: timedelta, time: str = "received_at"
) -> pl.LazyFrame:
    """Assign `_cluster`: rows with the same `_content_id` chained together
    by consecutive `time` gaps no larger than `tolerance`
    (gap-and-island / "sessionization"). Cluster ids are unique across all
    content, not just within one content.

    A long chain of close-together rows can end up spanning more than
    `tolerance` end-to-end even though no single gap in it exceeds
    `tolerance` -- an accepted approximation, standard for this kind of
    event clustering.
    """
    starts_new_cluster = (
        (pl.col("_content_id") != pl.col("_content_id").shift(1))
        | ((pl.col(time) - pl.col(time).shift(1)) > tolerance)
    ).fill_null(value=True)  # the very first row
    return df.sort(["_content_id", time]).with_columns(
        _cluster=starts_new_cluster.cum_sum().cast(pl.Int64)
    )


def _cluster_baseline(baseline: pl.LazyFrame, estimates: pl.LazyFrame) -> pl.LazyFrame:
    """`_cluster` for each baseline decode in `baseline` -- see
    `TRANSMIT_DEDUPE_TOLERANCE`. `estimates` is `sat_clock`'s.
    """
    with_times = baseline.join(
        estimates.select("_row_id", "_transmitted_at"), on="_row_id", how="left"
    )
    timed = _cluster_by_content_and_time(
        with_times.filter(pl.col("_transmitted_at").is_not_null()),
        tolerance=TRANSMIT_DEDUPE_TOLERANCE,
        time="_transmitted_at",
    )
    untimed = with_times.filter(pl.col("_transmitted_at").is_null())
    # One with no estimate joins the same content's nearest cluster by
    # `received_at`, as before -- else it's clustered by that among its own.
    received = timed.group_by("_cluster").agg(
        pl.col("_content_id").first(), _received=pl.col("received_at").median()
    )
    distance = (pl.col("received_at") - pl.col("_received")).abs()
    joined = (
        untimed.join(received, on="_content_id", how="inner")
        .filter(distance <= BASELINE_DEDUPE_TOLERANCE)
        .group_by("_row_id")
        .agg(pl.col("_cluster").sort_by(distance, "_cluster").first())
    )
    alone = _cluster_by_content_and_time(
        untimed.join(joined, on="_row_id", how="anti"),
        tolerance=BASELINE_DEDUPE_TOLERANCE,
    ).with_columns(_cluster=-pl.col("_cluster"))  # apart from `timed`'s ids
    return pl.concat(
        [
            timed.select("_row_id", "_cluster"),
            joined.select("_row_id", "_cluster"),
            alone.select("_row_id", "_cluster"),
        ]
    ).join(baseline, on="_row_id")


def _assign_clusters(rows: pl.LazyFrame, estimates: pl.LazyFrame) -> pl.LazyFrame:
    """Decide which distinct packet each decode belongs to.

    Returns one `(_row_id, _cluster, _is_leftover)` row per input row:
    `(_cluster, _is_leftover)` is the distinct packet's key.

      - Baseline-decoder rows are clustered by content and when they were
        transmitted by the satellite's clock (`estimates`, from `sat_clock`),
        with `TRANSMIT_DEDUPE_TOLERANCE` -- see `_cluster_baseline`.
      - Every other row is matched to its nearest same-content baseline
        cluster: either its `received_at` falls within
        `OTHER_DECODER_TOLERANCE` of the cluster's observation-window span,
        or its own observation window overlaps that span.
      - Whatever's left is clustered against itself with the wide
        `OTHER_DECODER_TOLERANCE` (`_is_leftover`).

    Everything here works on narrow key/timestamp-only columns: the
    other-to-baseline join fans out to every same-content baseline cluster
    before the nearest is picked, so for content that repeats a lot (e.g.
    identical idle beacons) it's the one place the row count can blow up.
    """
    keys = ["_row_id", "_content_id", "received_at", "obs_start", "obs_end"]
    is_baseline = pl.col("_trust_rank").is_not_null()

    baseline = _cluster_baseline(rows.filter(is_baseline).select(keys), estimates)
    others = rows.filter(~is_baseline).select(keys)

    cluster_spans = baseline.group_by("_cluster").agg(
        pl.col("_content_id").first(),
        pl.col("obs_start").min().alias("cluster_obs_start"),
        pl.col("obs_end").max().alias("cluster_obs_end"),
    )
    window_overlap = (pl.col("obs_start") <= pl.col("cluster_obs_end")) & (
        pl.col("obs_end") >= pl.col("cluster_obs_start")
    )
    dist = pl.min_horizontal(
        (pl.col("received_at") - pl.col("cluster_obs_start")).abs(),
        (pl.col("received_at") - pl.col("cluster_obs_end")).abs(),
    )
    matched = (
        others.join(cluster_spans, on="_content_id", how="inner")
        .with_columns(
            _dist=pl.when(window_overlap)
            .then(pl.duration(microseconds=0))
            .otherwise(dist),
        )
        .filter(window_overlap | (dist <= OTHER_DECODER_TOLERANCE))
        .group_by("_row_id")
        # Nearest cluster; ties (e.g. a window overlapping several) go to the
        # earliest, so the output is deterministic run to run.
        .agg(pl.col("_cluster").sort_by(["_dist", "_cluster"]).first())
    )
    leftover = _cluster_by_content_and_time(
        others.join(matched, on="_row_id", how="anti"),
        tolerance=OTHER_DECODER_TOLERANCE,
    )

    return pl.concat(
        [
            baseline.select("_row_id", "_cluster", _is_leftover=pl.lit(value=False)),
            matched.select("_row_id", "_cluster", _is_leftover=pl.lit(value=False)),
            leftover.select("_row_id", "_cluster", _is_leftover=pl.lit(value=True)),
        ]
    )


def _aggregate_clusters(rows: pl.LazyFrame) -> pl.LazyFrame:
    """Collapse each cluster's decodes into its one distinct-packet row.

    Rows are ordered within a cluster baseline-first (by `_trust_rank`, then
    `received_at`), so `.first()` picks the highest-trust, earliest baseline
    decode when there is one, and `sources` lists baseline decodes first.

    For a baseline cluster, only rows from `BASELINE_DECODERS`'
    highest-trust decoder *present* (never a mix of both) contribute to the
    cluster's `received_at`: their median timestamp. Several ground stations
    catching the same overpass can be time-synced to within a few seconds of
    each other rather than exactly, and propagation delay between stations
    is only milliseconds -- so which single copy arrived "first" mostly
    reflects which station's clock happens to run behind, not which
    timestamp is more correct. The median cancels that symmetric clock skew
    out instead of picking a side of it; with only one copy (the common
    case) it's just that copy's own time.

    `rssi_db` is picked separately: askew_demod_from_file is preferred over
    any other decoder, and if several askew_demod_from_file decodes landed
    in the same cluster (e.g. multiple ground stations), the strongest
    (max) of their rssi_db values is used. Only when no
    askew_demod_from_file decode is present does it fall back to the
    cluster's first (highest-trust) row's value.

    A leftover cluster (no baseline decode at all) reports its earliest
    contributing decode as a best-effort `received_at`, with no
    `rssi_db`/`rs_*` values.
    """
    is_askew = pl.col("decoder") == ASKEW_DECODER
    # The highest-trust decoder's own rows within the cluster -- i.e. every
    # row tied for the lowest `_trust_rank` present, not just the first one.
    # Null (never true) for non-baseline rows.
    is_best_rank = pl.col("_trust_rank") == pl.col("_trust_rank").min()
    if_baseline = pl.when(~pl.col("_is_leftover"))
    return (
        rows.sort(
            [
                "_is_leftover",
                "_cluster",
                "_trust_rank",
                "received_at",
                # Tie-breakers only, so the picks below never depend on
                # input row order (which the streaming engine doesn't keep).
                "observation_id",
                "decoder",
                "time_in_file_ms",
                "csp_crc_source",
                "rssi_db",
                "rs_corrected_error_count",
            ],
            nulls_last=True,
        )
        .group_by(["_is_leftover", "_cluster"], maintain_order=True)
        .agg(
            pl.col("_content_id").first(),
            pl.col("received_at").filter(is_best_rank).median().alias("_baseline_at"),
            pl.col("received_at").min().alias("_earliest_at"),
            pl.col("decoder").filter(is_best_rank).first().alias("received_at_source"),
            pl.col("data_length_bytes").first(),
            pl.col("csp_crc_valid").first(),
            pl.col("csp_crc_source").first(),
            pl.coalesce(
                pl.col("rssi_db").filter(is_askew).max(),
                pl.col("rssi_db").first(),
            ).alias("rssi_db"),
            pl.col("rs_corrected_error_count").first(),
            pl.col("rs_correctable").first(),
            pl.col("decoder").unique().sort().alias("decoders"),
            pl.col("observation_id").unique().sort().alias("observation_ids"),
            pl.struct(*_SOURCE_FIELDS, "received_at").alias("sources"),
        )
        # Looked up only now, once per distinct packet, rather than carried
        # through the sort and group-by above.
        .join(
            rows.select("_content_id", "_data").unique("_content_id"),
            on="_content_id",
            how="left",
        )
        .with_columns(
            received_at=if_baseline.then("_baseline_at").otherwise("_earliest_at"),
            received_at_source=if_baseline.then("received_at_source")
            .otherwise(pl.lit("estimated"))
            .cast(RECEIVED_AT_SOURCE_ENUM),
            rssi_db=if_baseline.then("rssi_db"),
            rs_corrected_error_count=if_baseline.then("rs_corrected_error_count"),
            rs_correctable=if_baseline.then("rs_correctable"),
        )
    )


def _median_transmit_times(
    estimates: pl.LazyFrame, clusters: pl.LazyFrame
) -> pl.LazyFrame:
    """Each cluster's `transmitted_at_sat_clock`: the median over recordings,
    each counting once however many decoders decoded the packet in it.

    Apart from `_aggregate_clusters`, as a filtered median in that group-by
    takes about twice as long as this does.
    """
    cluster = ["_is_leftover", "_cluster"]
    # The upper middle one (waiting to be sent only makes an estimate early),
    # never a mean of two: a cluster can hold repeats of one packet, and
    # halfway between those nothing was transmitted.
    median = pl.col("_transmitted_at").dt.timestamp("us").quantile(0.5, "higher")
    return (
        estimates.filter(pl.col("_transmitted_at").is_not_null())
        .join(clusters, on="_row_id", how="inner")
        .group_by(*cluster, "observation_id")
        .agg(
            median.cast(pl.Int64)
            .cast(pl.Datetime("us", "UTC"))
            .alias("_transmitted_at")
        )
        .group_by(cluster)
        .agg(
            transmitted_at_sat_clock=median.cast(pl.Int64).cast(
                pl.Datetime("us", "UTC")
            )
        )
    )


def _finalize(df: pl.LazyFrame) -> pl.LazyFrame:
    """Encode the traceability columns to JSON and add id/bookkeeping columns."""
    quoted_decoders = pl.col("decoders").list.eval(pl.format('"{}"', pl.element()))
    df = df.with_columns(
        data_hex=pl.col("_data").bin.encode("hex"),
        decoders="[" + quoted_decoders.list.join(",") + "]",
        observation_ids=(
            "["
            + pl.col("observation_ids").cast(pl.List(pl.String)).list.join(",")
            + "]"
        ),
        packet_count=pl.col("sources").list.len(),
        sources="["
        + pl.col("sources")
        .list.eval(
            pl.element()
            .struct.with_fields(
                received_at=pl.field("received_at").dt.strftime(
                    "%Y-%m-%dT%H:%M:%S%.3fZ"
                )
            )
            .struct.json_encode()
        )
        .list.join(",")
        + "]",
    )
    df = df.with_columns(
        packet_id=(
            polars_hash.concat_str(
                [
                    "data_hex",
                    pl.col("received_at").dt.strftime("%Y-%m-%dT%H:%M:%S%.6fZ"),
                ]
            )
            .chash.sha2_256()
            .str.slice(0, 16)  # first 8 bytes
        )
    )
    return df.select(
        "packet_id",
        "data_hex",
        "data_length_bytes",
        "csp_crc_valid",
        "csp_crc_source",
        "received_at",
        "received_at_source",
        "transmitted_at_sat_clock",
        "rssi_db",
        "rs_corrected_error_count",
        "rs_correctable",
        "packet_count",
        "decoders",
        "observation_ids",
        "sources",
    ).sort("received_at", "packet_id")


def compute_distinct_packets(
    packets: pl.DataFrame | pl.LazyFrame, observations: pl.DataFrame | pl.LazyFrame
) -> pl.DataFrame:
    """Pure computation: `raw_packets`/`raw_observations` -> distinct packets.

    Args:
        packets: `raw_packets.parquet`, as exported by step 1 -- ideally a
            `pl.scan_parquet` LazyFrame, so the noise filters are pushed
            down into the scan.
        observations: `raw_observations.parquet`, as exported by step 1.

    Returns:
        One row per distinct received packet -- see module docstring for the
        merge/trust rules, and `_finalize` for the output schema.
    """
    # Materialized once up front: every branch below (clustering, matching,
    # the final aggregation) reads these rows and joins back on `_row_id`, so
    # they must all see the exact same `_row_id` assignment -- not depend on
    # the optimizer deduplicating the shared subplan.
    rows = (
        _prepare_rows(packets.lazy(), observations.lazy())
        .collect(engine="streaming")
        .lazy()
    )
    # Materialized too, as both aggregations below need it.
    estimates = sat_clock.estimate_transmit_times(rows).collect().lazy()
    clusters = _assign_clusters(rows, estimates).collect(engine="streaming").lazy()
    clustered_rows = rows.join(clusters, on="_row_id", how="inner")
    transmit_times = _median_transmit_times(estimates, clusters)
    packets_out = _aggregate_clusters(clustered_rows).join(
        transmit_times, on=["_is_leftover", "_cluster"], how="left"
    )
    return _finalize(packets_out).collect(engine="streaming")


def _observation_ids(packets: pl.LazyFrame) -> pl.Series:
    """The distinct observations in `packets`, ready to pass to `is_in`."""
    return (
        packets.select("observation_id")
        .unique()
        .collect(engine="streaming")["observation_id"]
        .implode()
    )


def _recompute_contents(
    packets_path: Path, observations: pl.LazyFrame, changed_partitions: set[str]
) -> tuple[pl.Series, pl.DataFrame]:
    """The incremental run's work: every content (as `data_hex`) with a
    decode in `changed_partitions` of `raw_packets`, or in a recording with an
    anchor there, and its distinct packets recomputed from every one of its
    decodes plus the anchors of their recordings."""
    files = partitions.partition_files(packets_path)
    is_baseline = pl.col("decoder").is_in(BASELINE_DECODERS)
    is_anchor = is_baseline & pl.col("data_hex").str.slice(
        2 * CSP_HEADER_SIZE, 2
    ).str.to_lowercase().is_in(sat_clock.ANCHOR_TYPE_HEX)
    changed_rows = pl.scan_parquet(
        [files[partition] for partition in sorted(changed_partitions)]
    )
    to_recompute = [changed_rows]
    if unchanged := [
        files[partition] for partition in files if partition not in changed_partitions
    ]:
        # A recording straddling a partition boundary: an anchor landing on one
        # side changes the times of the packets on the other.
        anchor_recordings = _observation_ids(changed_rows.filter(is_anchor))
        straddling = (
            pl.scan_parquet(unchanged)
            .select(_RAW_FIELDS)
            .filter(is_baseline & pl.col("observation_id").is_in(anchor_recordings))
            .collect(engine="streaming")
        )
        # Nearly always empty, and each input here costs a pass of its own.
        if not straddling.is_empty():
            to_recompute.append(straddling.lazy())
    contents = (
        pl.concat(
            [
                _prepare_rows(rows, observations).select(
                    data_hex=pl.col("_data").bin.encode("hex")
                )
                for rows in to_recompute
            ]
        )
        .unique()
        .collect(engine="streaming")["data_hex"]
    )
    # Every raw decode of these contents, wherever it is: its `data_hex` is
    # the content itself, or the content minus the CRC-32C that
    # `_complete_missing_crc` adds back. That can also catch some other
    # content's decodes (one that's another's prefix), so the result is cut
    # back down to `contents` -- those other contents' clusters are
    # incomplete here, and left as they are in the output.
    without_crc = contents.str.head(-2 * CSP_CRC32C_SIZE)
    is_candidate = (
        pl.col("data_hex")
        .str.to_lowercase()
        .is_in(pl.concat([contents, without_crc]).implode())
    )
    all_packets = pl.scan_parquet(packets_path).select(_RAW_FIELDS)
    # Collected, as matching on content is the expensive part of this scan
    # and both the anchors' lookup and the recomputation need the result.
    candidates = all_packets.filter(is_candidate).collect(engine="streaming")
    # Plus the anchors their times are interpolated between. Those bring in
    # incomplete clusters of their own, cut back out the same way.
    recordings = _observation_ids(candidates.lazy().filter(is_baseline))
    anchors = (
        all_packets.filter(is_anchor & pl.col("observation_id").is_in(recordings))
        .collect(engine="streaming")
        .filter(~is_candidate)
    )
    recomputed = compute_distinct_packets(
        pl.concat([candidates, anchors]), observations
    ).filter(pl.col("data_hex").is_in(contents.implode()))
    return contents, recomputed


def _run_incremental(
    packets_path: Path,
    observations: pl.LazyFrame,
    out_path: Path,
    changed_partitions: set[str],
) -> None:
    contents, recomputed = _recompute_contents(
        packets_path, observations, changed_partitions
    )
    previous = pl.scan_parquet(out_path)
    is_recomputed = pl.col("data_hex").is_in(contents.implode())
    affected_partitions = set(
        pl.concat(
            [
                previous.filter(is_recomputed).select(
                    partition=partitions.partition_expr()
                ),
                recomputed.lazy().select(partition=partitions.partition_expr()),
            ]
        )
        .unique()
        .collect()["partition"]
    )
    out_files = partitions.partition_files(out_path)
    recomputed_partitions = recomputed.with_columns(
        _partition=partitions.partition_expr()
    )
    rewritten: list[str] = []
    # A partition is only rewritten if its rows actually changed: recomputing a
    # content that recurs across partitions (identical packets weeks apart)
    # usually reproduces those other partitions' rows exactly, and leaving their
    # files alone is what keeps step 3 from re-decoding them.
    for partition in sorted(affected_partitions):
        previous_partition = (
            pl.read_parquet(out_files[partition])
            if partition in out_files
            else recomputed.clear()
        )
        updated = pl.concat(
            [
                previous_partition.filter(~is_recomputed),
                recomputed_partitions.filter(pl.col("_partition") == partition).drop(
                    "_partition"
                ),
            ]
        ).sort("received_at", "packet_id")
        if not updated.equals(previous_partition):
            partitions.write_frame(updated, out_path, partitions={partition})
            rewritten.append(partition)
    logger.info(
        f"Done. Recomputed {plural(recomputed.height, 'distinct packet')} of "
        f"{plural(len(contents), 'content')} seen in changed raw partition(s) "
        f"{sorted(changed_partitions)}; partition(s) {rewritten} of {out_path} changed."
    )


def run(*, data_dir: Path = DEFAULT_DATA_DIR, incremental: bool = False) -> None:
    """Recompute `distinct_packets_over_time.parquet` from step 1's exports.

    Reads `raw_packets.parquet`/`raw_observations.parquet` from `data_dir`
    (where step 1 exports them) and writes the result back into the same
    directory -- parquet-in-parquet-out, no database involved.

    With `incremental`, only what changed since the last run is reprocessed
    (see the module docstring) -- falling back to a full run when there's
    no record of a previous one to go from.
    """
    packets_path = data_dir / "raw_packets.parquet"
    observations_path = data_dir / "raw_observations.parquet"
    for path in (packets_path, observations_path):
        if not path.exists():
            msg = f"{path} not found -- run step_1 first."
            raise FileNotFoundError(msg)

    out_path = data_dir / OUTPUT_FILENAME
    input_signatures = partitions.signatures(packets_path)
    observations = pl.scan_parquet(observations_path)
    changed_partitions = (
        partitions.changed_input_partitions(out_path, input_signatures)
        if incremental
        else None
    )
    if changed_partitions is not None:
        if changed_partitions:
            _run_incremental(packets_path, observations, out_path, changed_partitions)
        else:
            logger.info("Done. No raw packets changed since the last run.")
    else:
        _run_full(packets_path, observations, out_path)
    partitions.write_state(out_path, input_signatures)


def _run_full(packets_path: Path, observations: pl.LazyFrame, out_path: Path) -> None:
    packets = pl.scan_parquet(packets_path)
    # Both counts come straight from the parquet footers.
    raw_packet_count = packets.select(pl.len()).collect().item()
    raw_observation_count = observations.select(pl.len()).collect().item()
    logger.info(
        f"Scanning {raw_packet_count:,} raw packets across "
        f"{raw_observation_count:,} raw observations "
        f"from {packets_path}."
    )

    result_df = compute_distinct_packets(packets, observations)
    partitions.write_frame(result_df, out_path)

    stats = result_df.select(
        distinct=pl.len(),
        contributing=pl.col("packet_count").sum(),
        mean=pl.col("packet_count").mean(),
        median=pl.col("packet_count").median(),
    ).row(0, named=True)
    logger.info(
        f"Done. {plural(stats['distinct'], 'distinct packet')} written to {out_path}."
    )
    logger.info(
        f"On average, each packet was received+decoded "
        f"{stats['mean']:.2f} times (mean) "
        f"or {stats['median']:.1f} times (median)."
    )

    # `raw_packet_count` includes rows compute_distinct_packets drops before
    # grouping (empty data_hex, RS-uncorrectable sso frames) -- those were
    # never "received+decoded copies" of anything, so they're excluded here
    # rather than inflating the ratio above.
    dropped_packets = raw_packet_count - stats["contributing"]
    logger.info(
        f"{raw_packet_count:,} raw packets loaded, "
        f"{dropped_packets:,} dropped as noise (e.g., RS errors, empty data_hex), "
        f"{stats['contributing']:,} received+decoded into "
        f"{stats['distinct']:,} distinct packets."
    )
