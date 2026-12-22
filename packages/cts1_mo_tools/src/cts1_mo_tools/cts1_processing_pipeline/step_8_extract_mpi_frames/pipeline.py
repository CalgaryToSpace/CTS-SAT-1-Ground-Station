"""Step 8: extract MPI telemetry frames from bulk file downlinks.

How the firmware writes an MPI science data file (see the OBC firmware's
`rtos_mpi_tasks.c`/`mpi_command_handling.c`):

    {"mpi_start":1,"uptime_ms":...,"timestamp_ms":...}      <- file header
    [20480 bytes of raw MPI UART stream]
    {"uptime_ms":...,"timestamp":"..._E","timestamp_ms":...} <- timestamp
    [20480 bytes of raw MPI UART stream]
    {"uptime_ms":...,"timestamp":"..._E","timestamp_ms":...} <- timestamp
    ...
    {"data_lost_bytes": 0, "time_taken_ms": ..., ...}        <- file footer

(Files are opened in append mode, so one file can hold several such
recordings back to back.) Every timestamp marks the moment its preceding
20480-byte buffer was written, so each pair of consecutive timestamps
brackets exactly 20480 bytes of MPI data. The MPI streams fixed-size
frames (`0x0C 0xFF 0xFF 0x0C` sync, 2-byte frame counter, housekeeping,
pixels, CRC-16 -- see `_parse_frame`), and since the buffers aren't aligned
to frames, a frame regularly has a timestamp JSON wedged into the middle of
it, which has to be carved back out.

The file comes down as `BULK_FILE_DOWNLINK` packets carrying a byte offset
and up to 195 bytes each -- but nothing saying *which* file. The same
offsets get downlinked again and again (re-downlinks of one file over many
passes, and other files entirely), so the core problem is working out
which chunks belong together:

  1. Distinct chunks: packets with the same offset and bytes are the same
     chunk (e.g. one file region downlinked over several passes). Only
     chunks that look like MPI data (a sync word or one of the JSON
     markers) are considered.
  2. Files: step 7 works out which file each packet is of, from the
     downlink headers and the beacons naming the file being downlinked
     (`bulk_chunk_attributions.parquet`). A chunk whose packets step 7 put
     into exactly one file (`in_file`) is that file's, and each file's
     chunks are one component -- laid out by their offsets, so its gaps
     need no bridging. A chunk step 7 put into two different files is
     treated as of no file.
  3. Content linking, for the chunks of no file: they're linked into
     groups (union-find), where every link is evidence the two chunks are
     contiguous bytes of the same file. A group linked the same way to
     chunks of one file (and no other) joins that file's component; the
     other groups are components of their own. The links:
       - Straddling frame: a chunk and a chunk starting where it ends are
         linked when the MPI frame spanning their boundary passes its
         CRC. The frame counter restarts at 0 on every recording, so a
         frame's leading header bytes come out identical across
         recordings -- the link only counts when the earlier chunk
         contributes at least `STRONG_LINK_MIN_LEADING_BYTES` (i.e. some
         pixel bytes) to that frame.
       - Received together: otherwise (a boundary that splits a frame in
         its header, or falls between frames), two adjacent chunks are
         linked when a copy of each was received in the same SatNOGS
         observation within a few seconds of each other -- i.e. they were
         consecutive packets of one downlink. The same rule bridges over up
         to `MAX_BRIDGED_CHUNKS` never-received chunks. Only `received_at`s
         from a decoder with per-frame timing count (some, e.g.
         gr_satellites_pdu, report the observation's end time for every
         frame).
       - Overlap: chunks at non-aligned offsets (a downlink started at an
         arbitrary offset) are linked when at least
         `OVERLAP_LINK_MIN_BYTES` of their overlap is identical.
     A boundary with more than one candidate is left unlinked. A byte that
     two of a component's chunks disagree on is treated as never received.
     Then components separated by a run of never-received chunks too long
     to bridge are joined, each to the next one in its file, by frame
     counter -- by the same rule: a component of no file into the one
     file's it's joined to (each received run of a file's component is a
     candidate, so a stretch of no file can fill a gap in it), or to other
     components of no file. A join: when the first CRC-valid frame after
     the gap has exactly the counter the last one before it predicts (one
     more per frame length of data in between, allowing for a JSON
     timestamp every 20480 bytes), with the same frame length and
     integration period, at most
     `COUNTER_LINK_MAX_GAP_BYTES` on. The counter restarts at 0 on every
     recording, so two recordings with the same settings line up at the
     same offsets -- so a copy of each component must also have been
     received within `SAME_PASS_MAX_SECONDS` of the other: one pass, so
     one downlink, so one file. Components that overlap, or with more than
     one candidate, are left apart.
  4. Anchors: the JSON timestamps found in each component. Two
     consecutive timestamps form an anchor span when the data between
     them is exactly 20480 bytes (one block), or up to `_MAX_SPAN_BLOCKS`
     x 20480 plus a plausible JSON length per never-received timestamp in
     between. Each missing timestamp starts exactly 20480 bytes after the
     last; with more than one missing, every split of their total length
     that fits whatever bytes of them were received is tried, and the
     span is only kept if exactly one split gives consistent frames (or
     all of those that do agree on every frame). Both timestamps must
     share a real time-sync source (not `N`, never synced), and their
     `timestamp_ms` and `uptime_ms` must advance by the same amount (no
     time resync between them).
  5. Frames: every frame whose last byte falls inside an anchor span, with
     all its bytes received, is parsed. A span is dropped as a whole if
     any of its frames fails its CRC, or if its frames' counters don't
     advance exactly in step with their positions (one frame per frame
     length -- otherwise the MPI data rate wasn't constant, e.g. data was
     lost onboard).
  6. Fitting (`timing_method` "fitted"): the firmware takes each
     timestamp after polling for the full buffer and writing it to flash,
     instead of using the buffer-full time it already has (a bug:
     https://github.com/CalgaryToSpace/CTS-SAT-1-OBC-Firmware/issues/696).
     So they lag the true buffer-full time by that latency -- usually
     ~100ms, give or take a few tens of ms, but now and then seconds (up
     to 6s seen). Were the timestamps the buffer-full times, plain
     interpolation would be exact and none of this would be needed. A
     late timestamp can't be told from a slow block by its span alone, but
     the MPI streams at a steady rate, so a run of `_MIN_FIT_TIMESTAMPS`+
     consecutive timestamps (each pair an anchor span) shows it: `uptime_ms`
     against blocks of data since the run's first timestamp is a straight
     line, with the late ones above it. The line is fitted robustly
     (Theil-Sen slope, median intercept), and every frame in the run's
     spans -- and in the blocks just beyond its two ends -- is timed on
     it, by where its last byte falls. A fit is only used if it holds up:
     at least half the timestamps within `FIT_ON_TIME_MS` of the line, and
     none more than `FIT_MAX_EARLY_MS` below it (a timestamp can't be
     early, so one that is means the rate wasn't steady).
  7. Interpolation (`timing_method` "interpolated"), for spans no fit
     covers: a frame's `collected_at` is linearly interpolated between its
     span's two timestamps, by where its last byte falls within the span's
     MPI data -- i.e. roughly when the frame finished arriving at the OBC
     (and so it lags by the write latency, as above). With no line to show
     which of the two timestamps is late, spans whose per-block duration is
     more than `BLOCK_DURATION_TOLERANCE` off from the median of their
     recording (the spans after the same `mpi_start` header in the
     component) are dropped.
  8. Extrapolation (`timing_method` "extrapolated"): a block next to a
     synced timestamp but with nothing received on its other side (most
     often where the received data runs out) is timed from that one
     timestamp, at the MPI data rate measured as the median over every
     anchor span with the same frame length and integration period. Its
     frames get the same all-or-nothing consistency check as a span's.
     This includes the first block of a recording, which can't make a
     span (its header is written before the MPI's 5s power-on delay): the
     firmware doesn't reset its buffer index between recordings, so that
     block can start with stale frames from the previous recording, which
     fail the counter check and drop the block. Not extrapolated: a block
     whose other timestamp was received but rejected (unsynced, resynced,
     odd duration, inconsistent frames), as the timestamps are suspect.

The same frame recovered more than once is kept once, preferring
fitted, then interpolated, over extrapolated, then the narrowest anchor span, then one
from a file's component (its `file_path` set). Every
distinct CRC-valid frame received but not kept is tallied by why (see
`compute_mpi_frames_with_outcomes`).

Frames are then grouped into MPI collections (`assign_mpi_collections`):
runs of frames from one recording, at most `MPI_COLLECTION_MAX_DURATION`
long, each identified by its first frame (time and counter). Step 10
summarizes each collection, alongside the satellite's own analyses of its
MPI data files.

Like steps 2-7, this step is parquet-in-parquet-out and reprocesses from
scratch on every run. It reads steps 3 and 7's outputs.
"""

from __future__ import annotations

__all__ = [
    "BLOCK_DURATION_TOLERANCE",
    "BOARD_TEMPERATURE_COUNTS_PER_C",
    "COUNTER_LINK_MAX_GAP_BYTES",
    "DEFAULT_DATA_DIR",
    "MAX_BRIDGED_CHUNKS",
    "MPI_BUFFER_LEN",
    "MPI_COLLECTION_MAX_DURATION",
    "MPI_SYNC",
    "OUTPUT_FILENAME",
    "OVERLAP_LINK_MIN_BYTES",
    "SAME_PASS_MAX_SECONDS",
    "STRONG_LINK_MIN_LEADING_BYTES",
    "assign_mpi_collections",
    "compute_mpi_frames",
    "compute_mpi_frames_with_outcomes",
    "mpi_crc16",
    "run",
]

import binascii
import re
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import combinations, pairwise, product
from typing import TYPE_CHECKING, Any, Literal, cast

import orjson
import polars as pl
from loguru import logger

from cts1_mo_tools.cts1_decode_satnogs_packets import (
    BULK_DOWNLINK_MAX_DATA,
    MAX_VALID_EPOCH_MS,
)
from cts1_mo_tools.cts1_processing_pipeline.step_2_deduplicate_packets.pipeline import (
    BASELINE_DECODERS,
    DEMOD_DECODER,
)
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_7_reassemble_downlinked_files import (
    pipeline as step_7_pipeline,
)
from cts1_mo_tools.plural import plural

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator
    from pathlib import Path

DEFAULT_DATA_DIR = step_3_pipeline.DEFAULT_DATA_DIR
OUTPUT_FILENAME = "mpi_frames.parquet"

MPI_SYNC = b"\x0c\xff\xff\x0c"
# Bytes of MPI data the firmware writes between two timestamp JSONs.
MPI_BUFFER_LEN = 20480
# Frame layout: 20 header bytes, 2 bytes per pixel, 2 CRC bytes.
_FRAME_HEADER_LEN = 20
_FRAME_CRC_LEN = 2
_FRAME_FIXED_LEN = _FRAME_HEADER_LEN + _FRAME_CRC_LEN
_MAX_PIXEL_INDEX = 132
_MAX_FRAME_LEN = _FRAME_FIXED_LEN + 2 * (_MAX_PIXEL_INDEX + 1)

# Linking thresholds -- see the module docstring.
STRONG_LINK_MIN_LEADING_BYTES = _FRAME_HEADER_LEN + 4
OVERLAP_LINK_MIN_BYTES = 100
MAX_BRIDGED_CHUNKS = 3
# Consecutive packets of one downlink go out ~250ms apart; this leaves
# plenty of room for retries and ground station clock jitter while still
# being far shorter than any downlink of a different file could be.
_RECEIVED_TOGETHER_MAX_SECONDS = 10.0
_RECEIVED_TOGETHER_SECONDS_PER_BRIDGED_CHUNK = 1.0
_RECEIVED_TOGETHER_MIN_SECONDS = -1.0  # Allows for decoders' 1s-granularity.
# Joining components by frame counter -- see the module docstring. A pass
# lasts at most ~15 minutes.
SAME_PASS_MAX_SECONDS = 15 * 60

# Anchor span sanity checks -- see the module docstring.
_MAX_SPAN_BLOCKS = 3
_MISSING_TIMESTAMP_LEN_RANGE = (100, 200)
_UNSYNCED_TIME_SOURCE = "N"
_MAX_RESYNC_DRIFT_MS = 2
_BLOCK_DURATION_RANGE_MS = (1_000, 60_000)
BLOCK_DURATION_TOLERANCE = 0.10
_MIN_SPANS_FOR_MEDIAN = 3
# Fitting a run of timestamps -- see the module docstring.
_MIN_FIT_TIMESTAMPS = 4
FIT_ON_TIME_MS = 250
FIT_MAX_EARLY_MS = 500
# As far as an anchor span can reach.
COUNTER_LINK_MAX_GAP_BYTES = _MAX_SPAN_BLOCKS * MPI_BUFFER_LEN

# How a kept frame was timed (`timing_method`), best first.
_FITTED = "fitted"
_INTERPOLATED = "interpolated"
_EXTRAPOLATED = "extrapolated"
# What became of a received frame -- see `compute_mpi_frames_with_outcomes`.
_KEPT_FITTED = "kept: fitted to a run of timestamps"
_KEPT_INTERPOLATED = "kept: interpolated between two timestamps"
_KEPT_EXTRAPOLATED = "kept: extrapolated from one timestamp"
_KEPT_BY_METHOD = {
    _FITTED: _KEPT_FITTED,
    _INTERPOLATED: _KEPT_INTERPOLATED,
    _EXTRAPOLATED: _KEPT_EXTRAPOLATED,
}
_LOST_NO_TIMESTAMP = "lost: no timestamp received in its piece of the file"
_LOST_TOO_FAR = "lost: no usable timestamp within one block"
_LOST_STALE_FIRST_BLOCK = "lost: stale first block of a recording (firmware bug)"
_LOST_LAYOUT = "lost: too many timestamps missing in a row to place them"
_LOST_UNSYNCED = "lost: clock unsynced, or resynced, at its timestamp(s)"
_LOST_DURATION = "lost: unusual block duration between its timestamps"
_LOST_INCONSISTENT = "lost: CRC/frame counter mismatch in its block(s)"
_LOST_NO_RATE = "lost: no data rate measured for its frame length/integration period"
# A pair of timestamps that made an anchor span.
_TIMED = "timed"
# Pairs of timestamps whose blocks can still be extrapolated into: ones
# that aren't both timestamps, or are too far apart to make a span.
_OPEN_PAIR_OUTCOMES = (None, _LOST_LAYOUT)

# MPI collections -- see `assign_mpi_collections`.
MPI_COLLECTION_MAX_DURATION = timedelta(minutes=20)
# A counter drop this small, between frames this close in time, isn't a
# new recording, but two frames timed from different timestamps landing
# slightly out of order (e.g. the two ends of a block extrapolated from
# either side). A recording too short to reach it couldn't be timed anyway:
# that takes at least a 20480-byte block.
_MAX_OUT_OF_ORDER_FRAMES = 64
_MAX_OUT_OF_ORDER_TIME = timedelta(seconds=2)

# Inner dome voltage from its 12-bit ADC counts:
#   V = V_REF * (counts / 2^12 - 0.05) / 0.1533, with V_REF = 2.50 V.
_INNER_DOME_ADC_MASK = 0xFFF
_INNER_DOME_ADC_FULL_SCALE = 4096
_INNER_DOME_ADC_V_REF = 2.50
_INNER_DOME_ADC_OFFSET = 0.05
_INNER_DOME_ADC_GAIN = 0.1533
BOARD_TEMPERATURE_COUNTS_PER_C = 128.0

# The firmware's JSON markers never contain braces. The `\Z` alternative
# also catches one cut off at the end of the buffer (only used when
# checking a chunk boundary, where the rest is in the next chunk).
_MARKER_RE = re.compile(rb'\{"(?:mpi_start|uptime_ms|data_lost_bytes)"[^{}]{0,250}\}')
_MARKER_OR_TRUNCATED_RE = re.compile(
    rb'\{"(?:mpi_start|uptime_ms|data_lost_bytes)"[^{}]{0,250}(?:\}|\Z)'
)
_TIMESTAMP_STR_RE = re.compile(r"(?P<sync_epoch>\d+)\+\d+_(?P<source>\w)")
_LOOKS_LIKE_MPI_RE = re.compile(
    re.escape(MPI_SYNC) + rb'|\{"(?:mpi_start|uptime_ms|data_lost_bytes)"'
)

# What can sit between a JSON marker's braces: printable ASCII.
_MARKER_INNER_BYTES = frozenset(range(0x20, 0x7F)) - set(b"{}")

_BIT_REVERSED_BYTES = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))

_OUTPUT_SCHEMA = {
    "collected_at": pl.Datetime("us", "UTC"),
    "obc_uptime_ms": pl.Int64,
    "ms_since_time_sync": pl.Int64,
    "time_sync_source": pl.String,
    "timing_method": pl.String,  # "interpolated" or "extrapolated"
    "anchor_span_blocks": pl.Int64,  # Null when extrapolated.
    "anchor_before_at": pl.Datetime("us", "UTC"),
    "anchor_after_at": pl.Datetime("us", "UTC"),
    "frame_counter": pl.Int64,
    # The MPI collection the frame is in, by its first frame: see
    # `assign_mpi_collections`.
    "collection_started_at": pl.Datetime("us", "UTC"),
    "collection_first_frame_counter": pl.Int64,
    "board_temperature_c": pl.Float64,
    "firmware_version": pl.Int64,
    "detector_status": pl.Int64,
    "inner_dome_voltage_setting": pl.Int64,
    "inner_dome_scan_index": pl.Int64,
    "inner_dome_voltage_adc": pl.Int64,
    "inner_dome_voltage_v": pl.Float64,
    "first_pixel_index": pl.Int64,
    "last_pixel_index": pl.Int64,
    "integration_period": pl.Int64,
    "pixels": pl.String,  # JSON array, e.g. "[2003,2002,...]"
    # The file on the satellite it was downlinked as part of, by step 7's
    # attribution; null where only the content linked its chunks.
    "file_path": pl.String,
    "file_offset": pl.Int64,
    "first_received_at": pl.Datetime("us", "UTC"),
    "last_received_at": pl.Datetime("us", "UTC"),
    # How many times the whole frame was received: the fewest distinct
    # `everything_decoded` packets carrying any one of its chunks.
    "times_received": pl.Int64,
    "packet_ids": pl.String,  # JSON array, e.g. '["ab12","cd34"]'
}


def mpi_crc16(data: bytes) -> int:
    """The MPI frame CRC (CRC-16/MCRF4XX: poly 0x1021 reflected, init
    0xFFFF, no final XOR), over everything in the frame before the CRC.

    `binascii.crc_hqx` is the same polynomial unreflected, so it's run on
    bit-reversed bytes and its result bit-reversed back.
    """
    crc = binascii.crc_hqx(data.translate(_BIT_REVERSED_BYTES), 0xFFFF)
    return int(f"{crc:016b}"[::-1], 2)


def _frame_len_at(stream: bytes | bytearray, start: int) -> int | None:
    """The length of the frame starting at `start`, from its pixel index
    header bytes, or None if those bytes are out of range/nonsensical.
    """
    if start + _FRAME_HEADER_LEN > len(stream):
        return None
    first, last = stream[start + 16], stream[start + 17]
    if not first <= last <= _MAX_PIXEL_INDEX:
        return None
    return _FRAME_FIXED_LEN + 2 * (last - first + 1)


def _frame_crc_ok(frame: bytes) -> bool:
    return mpi_crc16(frame[:-_FRAME_CRC_LEN]) == int.from_bytes(frame[-2:], "big")


def _parse_frame(frame: bytes) -> dict[str, Any]:
    """Decode one CRC-checked MPI frame's fields (all words big-endian)."""

    def u16(i: int) -> int:
        return int.from_bytes(frame[i : i + 2], "big")

    inner_dome_adc = u16(14)
    pixel_count = (len(frame) - _FRAME_FIXED_LEN) // 2
    pixels = [u16(_FRAME_HEADER_LEN + 2 * i) for i in range(pixel_count)]
    return {
        "frame_counter": u16(4),
        "board_temperature_c": (
            int.from_bytes(frame[6:8], "big", signed=True)
            / BOARD_TEMPERATURE_COUNTS_PER_C
        ),
        "firmware_version": frame[8],
        "detector_status": u16(9),
        "inner_dome_voltage_setting": u16(11),
        "inner_dome_scan_index": frame[13],
        "inner_dome_voltage_adc": inner_dome_adc,
        "inner_dome_voltage_v": (
            _INNER_DOME_ADC_V_REF
            * (
                (inner_dome_adc & _INNER_DOME_ADC_MASK) / _INNER_DOME_ADC_FULL_SCALE
                - _INNER_DOME_ADC_OFFSET
            )
            / _INNER_DOME_ADC_GAIN
        ),
        "first_pixel_index": frame[16],
        "last_pixel_index": frame[17],
        "integration_period": u16(18),
        "pixels": orjson.dumps(pixels).decode(),
    }


@dataclass(slots=True)
class _Sighting:
    """One received packet carrying a chunk."""

    packet_id: str
    received_at: datetime | None
    observation_ids: frozenset[int]
    # Whether `received_at` is this packet's own time, rather than e.g. its
    # observation's end time -- see `_load_chunks`.
    has_own_time: bool
    # The file step 7 put this packet's bytes into, if any.
    file_path: str | None = None


@dataclass(slots=True)
class _Chunk:
    """One distinct (offset, bytes) chunk, and every packet that carried it."""

    offset: int
    data: bytes
    sightings: list[_Sighting] = field(default_factory=list[_Sighting])

    @property
    def end(self) -> int:
        return self.offset + len(self.data)

    @property
    def file_paths(self) -> set[str]:
        """Every file step 7 put one of this chunk's packets into."""
        return {s.file_path for s in self.sightings if s.file_path is not None}


def _load_chunks(
    decoded_packets: pl.DataFrame, file_of: dict[str, str]
) -> list[_Chunk]:
    """Every distinct MPI-looking chunk among the CRC-valid bulk packets,
    each packet with the file `file_of` (packet ID -> path) puts it in.

    A packet's `received_at` is its own time when it came from a baseline
    decoder, or else (step 2's "estimated", the earliest of its decodes)
    when satnogs_client_live_data was one of its decoders.
    """
    rows = decoded_packets.filter(
        (pl.col("packet_type") == "BULK_FILE_DOWNLINK")
        & pl.col("csp_crc_valid")
        & pl.col("bulk_file_offset").is_not_null()
        & pl.col("bulk_data_hex").is_not_null()
    ).select(
        "packet_id",
        "received_at",
        pl.col("received_at_source").cast(pl.String),
        "decoders",
        "observation_ids",
        "bulk_file_offset",
        "bulk_data_hex",
    )
    chunks: dict[tuple[int, bytes], _Chunk] = {}
    for (
        packet_id,
        received_at,
        source,
        decoders,
        obs_ids,
        offset,
        data_hex,
    ) in rows.iter_rows():
        data = bytes.fromhex(data_hex)
        if not data or not _LOOKS_LIKE_MPI_RE.search(data):
            continue
        chunk = chunks.setdefault((offset, data), _Chunk(offset, data))
        chunk.sightings.append(
            _Sighting(
                packet_id=packet_id,
                received_at=received_at,
                observation_ids=frozenset(orjson.loads(obs_ids or "[]")),
                has_own_time=(
                    source in BASELINE_DECODERS
                    or DEMOD_DECODER in orjson.loads(decoders or "[]")
                ),
                file_path=file_of.get(packet_id),
            )
        )
    return list(chunks.values())


def _carve_markers(
    data: bytes, positions: list[int], pattern: re.Pattern[bytes]
) -> tuple[bytes, list[int]]:
    """Remove every JSON marker matching `pattern` from `data`, and map each
    of `positions` (indexes into `data`) to where it lands afterwards (a
    position inside a removed marker lands at that marker's start).
    """
    out = bytearray()
    removed: list[tuple[int, int]] = []
    last = 0
    for m in pattern.finditer(data):
        out += data[last : m.start()]
        removed.append((m.start(), m.end()))
        last = m.end()
    out += data[last:]
    mapped: list[int] = []
    for pos in positions:
        shift = sum(min(end, pos) - start for start, end in removed if start < pos)
        mapped.append(pos - shift)
    return bytes(out), mapped


_StraddleEvidence = Literal["strong", "weak", "fail"] | None


def _straddle_evidence(first: bytes, second: bytes) -> _StraddleEvidence:
    """What the MPI frame spanning the `first`|`second` boundary says about
    `second` directly following `first` in the same file.

    "strong"/"weak": it passes its CRC, with `first` contributing at least /
    fewer than `STRONG_LINK_MIN_LEADING_BYTES` of it. "fail": it doesn't
    pass. None: no frame spans the boundary in full.
    """
    stream, (boundary,) = _carve_markers(
        first + second, [len(first)], _MARKER_OR_TRUNCATED_RE
    )
    for m in re.finditer(re.escape(MPI_SYNC), stream):
        start = m.start()
        if start >= boundary:
            break
        frame_len = _frame_len_at(stream, start)
        if frame_len is None or start + frame_len <= boundary:
            continue
        if start + frame_len > len(stream):
            return None
        if not _frame_crc_ok(stream[start : start + frame_len]):
            return "fail"
        if boundary - start >= STRONG_LINK_MIN_LEADING_BYTES:
            return "strong"
        return "weak"
    return None


def _received_together(first: _Chunk, second: _Chunk, *, max_seconds: float) -> bool:
    """Whether a copy of `second` was received in the same observation as,
    and at most `max_seconds` after, a copy of `first`.
    """
    for a in first.sightings:
        if not a.has_own_time or a.received_at is None:
            continue
        for b in second.sightings:
            if (
                b.has_own_time
                and b.received_at is not None
                and a.observation_ids & b.observation_ids
                and _RECEIVED_TOGETHER_MIN_SECONDS
                <= (b.received_at - a.received_at).total_seconds()
                <= max_seconds
            ):
                return True
    return False


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def _adjacent_link(
    chunk: _Chunk, chunks: list[_Chunk], by_offset: dict[int, list[int]]
) -> tuple[int | None, str]:
    """The chunk (index) that follows `chunk` in its file, and the kind of
    link found -- (None, "") when there's no link, (None, "ambiguous") when
    there's more than one candidate.
    """
    # A chunk starting exactly where this one ends.
    following = by_offset.get(chunk.end, [])
    evidence = {j: _straddle_evidence(chunk.data, chunks[j].data) for j in following}
    strong = [j for j, e in evidence.items() if e == "strong"]
    together = [
        j
        for j, e in evidence.items()
        if e != "fail"
        and _received_together(
            chunk, chunks[j], max_seconds=_RECEIVED_TOGETHER_MAX_SECONDS
        )
    ]
    for candidates, kind in (
        (strong, "straddling_frame"),
        (together, "received_together"),
    ):
        if len(candidates) > 1:
            return None, "ambiguous"
        if candidates:
            return candidates[0], kind

    # A chunk a few never-received chunks further on.
    if len(chunk.data) != BULK_DOWNLINK_MAX_DATA:
        return None, ""
    for skipped in range(1, MAX_BRIDGED_CHUNKS + 1):
        max_seconds = (
            _RECEIVED_TOGETHER_MAX_SECONDS
            + skipped * _RECEIVED_TOGETHER_SECONDS_PER_BRIDGED_CHUNK
        )
        candidates = by_offset.get(chunk.end + skipped * len(chunk.data), [])
        together = [
            j
            for j in candidates
            if _received_together(chunk, chunks[j], max_seconds=max_seconds)
        ]
        if len(together) > 1:
            return None, "ambiguous"
        if together:
            return together[0], "bridged"
        if candidates:
            break
    return None, ""


def _overlap_links(
    chunks: list[_Chunk], by_offset: dict[int, list[int]]
) -> Iterator[tuple[int, int]]:
    """Every pair of chunks (indexes) at different alignments whose overlap
    is identical and at least `OVERLAP_LINK_MIN_BYTES` long.
    """
    sorted_offsets = sorted(by_offset)
    for oi, offset in enumerate(sorted_offsets):
        for other in sorted_offsets[oi:]:
            if other >= offset + BULK_DOWNLINK_MAX_DATA:
                break
            for i, j in product(by_offset[offset], by_offset[other]):
                a, b = chunks[i], chunks[j]
                overlap_end = min(a.end, b.end)
                if (
                    i != j
                    and overlap_end - b.offset >= OVERLAP_LINK_MIN_BYTES
                    and a.data[b.offset - a.offset : overlap_end - a.offset]
                    == b.data[: overlap_end - b.offset]
                ):
                    yield i, j


def _content_links(
    chunks: list[_Chunk],
) -> tuple[list[tuple[int, int]], Counter[str]]:
    """Every pair of `chunks` (indexes) that the content and reception times
    say are contiguous bytes of one file -- see the module docstring -- and
    a tally of link kinds.
    """
    by_offset: dict[int, list[int]] = defaultdict(list)
    for i, chunk in enumerate(chunks):
        by_offset[chunk.offset].append(i)
    links: list[tuple[int, int]] = []
    tally: Counter[str] = Counter()

    for i, chunk in enumerate(chunks):
        j, kind = _adjacent_link(chunk, chunks, by_offset)
        if kind:
            tally[kind] += 1
        if j is not None:
            links.append((i, j))
    for link in _overlap_links(chunks, by_offset):
        links.append(link)
        tally["overlap"] += 1
    return links, tally


def _attributed_file(chunk: _Chunk, tally: Counter[str]) -> str | None:
    """The one file step 7 put `chunk`'s packets into, if just one."""
    paths = chunk.file_paths
    if len(paths) > 1:
        tally["chunks_in_two_files"] += 1
        return None
    return next(iter(paths), None)


def _unattributed_groups(
    files: list[str | None], links: list[tuple[int, int]]
) -> tuple[_UnionFind, dict[int, set[str]]]:
    """The items of no file grouped by the `links` among them, and which
    files each group (by its root) links to.
    """
    uf = _UnionFind(len(files))
    for i, j in links:
        if files[i] is None and files[j] is None:
            uf.union(i, j)
    linked_files: dict[int, set[str]] = defaultdict(set)
    for i, j in links:
        for item, other in ((i, files[j]), (j, files[i])):
            if files[item] is None and other is not None:
                linked_files[uf.find(item)].add(other)
    return uf, linked_files


def _merge_into_files(
    files: list[str | None], links: list[tuple[int, int]], tally: Counter[str]
) -> list[tuple[str | None, list[int]]]:
    """Items (indexes, each of the file `files` says or None) grouped by
    `links` into (file, members) groups with at most one file each: the
    items of no file linked among themselves, and each such group into the
    one file it links to, if it links to only one -- see the module
    docstring. Links between two items of files are ignored. Tallies the
    items joined to a file, and the groups left apart for linking to two.
    """
    uf, linked_files = _unattributed_groups(files, links)
    by_file: dict[str, list[int]] = defaultdict(list)
    unattributed: dict[int, list[int]] = defaultdict(list)
    for i, path in enumerate(files):
        if path is not None:
            by_file[path].append(i)
        else:
            unattributed[uf.find(i)].append(i)
    rest: list[tuple[str | None, list[int]]] = []
    for root, members in unattributed.items():
        paths = linked_files.get(root, set())
        if len(paths) == 1:
            by_file[next(iter(paths))] += members
            tally["joined_to_file"] += len(members)
            continue
        if paths:
            tally["linked_to_two_files"] += 1
        rest.append((None, members))
    return [*sorted(by_file.items()), *rest]


def _components(chunks: list[_Chunk], tally: Counter[str]) -> list[_Component]:
    """`chunks` laid out into components, each (as far as can be told) of
    one file -- see the module docstring. Tallies how in `tally`.

    One component per file step 7 attributed chunks to, extended by every
    group of unattributed chunks linked (by content, then by frame counter)
    to it and no other file; the rest by content and frame counter alone.
    """
    files = [_attributed_file(chunk, tally) for chunk in chunks]
    links, link_tally = _content_links(chunks)
    tally.update(link_tally)
    components = [
        _assemble([chunks[i] for i in members], path)
        for path, members in _merge_into_files(files, links, tally)
    ]
    components = _join_by_counters(components, tally)
    tally["file_components"] = sum(c.file_path is not None for c in components)
    tally["file_chunks"] = sum(
        len(c.chunks) for c in components if c.file_path is not None
    )
    return components


@dataclass(slots=True)
class _Component:
    """A component's chunks laid out into one sparse byte buffer."""

    base: int  # File offset of `data[0]`.
    data: bytearray
    have: bytearray  # 1 where `data` holds a received, uncontested byte.
    chunks: list[_Chunk]  # Sorted by offset.
    chunk_offsets: list[int]
    conflicting_bytes: int
    # The file it is, when its chunks are by step 7's attribution.
    file_path: str | None = None

    def has_all(self, start: int, end: int) -> bool:
        """Whether every byte in file offsets [start, end) is present."""
        lo, hi = start - self.base, end - self.base
        return lo >= 0 and hi <= len(self.have) and all(self.have[lo:hi])

    def get(self, start: int, end: int) -> bytes:
        return bytes(self.data[start - self.base : end - self.base])

    def chunks_covering(self, start: int, end: int) -> list[_Chunk]:
        first = bisect_left(self.chunk_offsets, start - BULK_DOWNLINK_MAX_DATA)
        return [c for c in self.chunks[first:] if c.offset < end and c.end > start]


def _assemble(chunks: list[_Chunk], file_path: str | None = None) -> _Component:
    chunks = sorted(chunks, key=lambda c: c.offset)
    base = chunks[0].offset
    size = max(c.end for c in chunks) - base
    data = bytearray(size)
    have = bytearray(size)
    contested = bytearray(size)
    for chunk in chunks:
        lo = chunk.offset - base
        for k, value in enumerate(chunk.data):
            pos = lo + k
            if contested[pos]:
                continue
            if have[pos] and data[pos] != value:
                contested[pos] = 1
                have[pos] = 0
            else:
                data[pos] = value
                have[pos] = 1
    return _Component(
        base=base,
        data=data,
        have=have,
        chunks=chunks,
        chunk_offsets=[c.offset for c in chunks],
        conflicting_bytes=sum(contested),
        file_path=file_path,
    )


@dataclass(slots=True, frozen=True)
class _Marker:
    start: int  # File offsets, end exclusive.
    end: int
    fields: dict[str, Any]

    @property
    def is_timestamp(self) -> bool:
        return "uptime_ms" in self.fields and not self.is_header

    @property
    def is_header(self) -> bool:
        return "mpi_start" in self.fields


def _find_markers(component: _Component) -> list[_Marker]:
    """Every fully-received, parseable JSON marker in `component`."""
    markers: list[_Marker] = []
    for m in _MARKER_RE.finditer(component.data):
        start, end = m.start() + component.base, m.end() + component.base
        if not component.has_all(start, end):
            continue
        try:
            fields = orjson.loads(m.group())
        except ValueError:
            continue
        if isinstance(fields, dict):
            markers.append(_Marker(start, end, cast("dict[str, Any]", fields)))
    return markers


@dataclass(slots=True, frozen=True)
class _AnchorSpan:
    """Two timestamp markers bracketing `blocks` x 20480 bytes of MPI data,
    plus the file offsets of any never-received timestamps between them.
    """

    before: _Marker
    after: _Marker
    blocks: int
    gaps: tuple[tuple[int, int], ...]
    sync_source: str

    @property
    def duration_ms(self) -> int:
        return self.after.fields["uptime_ms"] - self.before.fields["uptime_ms"]

    @property
    def ms_per_byte(self) -> float:
        return self.duration_ms / (self.blocks * MPI_BUFFER_LEN)


def _timestamp_fields(marker: _Marker) -> tuple[int, int, str, int] | None:
    """(uptime_ms, timestamp_ms, sync source letter, ms since that sync), if
    well-formed. The last two come from the `timestamp` string,
    "<epoch ms at last sync>+<ms since sync>_<source>" -- except the time
    since sync is worked out as `timestamp_ms` minus the sync epoch, as the
    firmware's own "<ms since sync>" is garbage: it's computed from the
    (truncated) epoch time where it expects the uptime. Workaround for
    https://github.com/CalgaryToSpace/CTS-SAT-1-OBC-Firmware/issues/676
    """
    uptime = marker.fields.get("uptime_ms")
    epoch_ms = marker.fields.get("timestamp_ms")
    timestamp = marker.fields.get("timestamp")
    if not (
        isinstance(uptime, int)
        and isinstance(epoch_ms, int)
        and isinstance(timestamp, str)
        and 0 < epoch_ms <= MAX_VALID_EPOCH_MS
    ):
        return None
    m = _TIMESTAMP_STR_RE.fullmatch(timestamp)
    if m is None:
        return None
    return uptime, epoch_ms, m["source"], epoch_ms - int(m["sync_epoch"])


def _synced_source(marker: _Marker) -> str | None:
    """The time-sync source of a well-formed, synced timestamp."""
    fields = _timestamp_fields(marker) if marker.is_timestamp else None
    if fields is None or fields[2] == _UNSYNCED_TIME_SOURCE:
        return None
    return fields[2]


def _span_sync_source(before: _Marker, after: _Marker) -> str | None:
    """The time-sync source both timestamps were taken under, if they're a
    usable pair: well-formed, synced, and with no time resync between them.
    """
    source = _synced_source(before)
    if source is None or _synced_source(after) != source:
        return None
    up_a, epoch_a = before.fields["uptime_ms"], before.fields["timestamp_ms"]
    up_b, epoch_b = after.fields["uptime_ms"], after.fields["timestamp_ms"]
    if abs((epoch_b - epoch_a) - (up_b - up_a)) > _MAX_RESYNC_DRIFT_MS:
        return None
    return source


def _could_be_missing_marker(component: _Component, start: int, end: int) -> bool:
    """Whether whatever bytes of file offsets [start, end) were received
    could be a JSON timestamp's: `{` first, `}` last, and printable ASCII
    without braces in between.
    """
    for pos in range(start, end):
        idx = pos - component.base
        if not (0 <= idx < len(component.have) and component.have[idx]):
            continue
        byte = component.data[idx]
        if pos == start:
            ok = byte == ord("{")
        elif pos == end - 1:
            ok = byte == ord("}")
        else:
            ok = byte in _MARKER_INNER_BYTES
        if not ok:
            return False
    return True


def _gap_layouts(
    component: _Component, pos: int, missing: int, total: int
) -> Iterator[tuple[tuple[int, int], ...]]:
    """Every way to fit `missing` never-received timestamps, `total` bytes
    long in all, the first at file offset `pos` and each next one
    `MPI_BUFFER_LEN` bytes after the last -- as their [start, end) offsets.
    """
    if missing == 0:
        if total == 0:
            yield ()
        return
    min_len, max_len = _MISSING_TIMESTAMP_LEN_RANGE
    for length in range(min_len, max_len + 1):
        rest = total - length
        if not min_len * (missing - 1) <= rest <= max_len * (missing - 1):
            continue
        if not _could_be_missing_marker(component, pos, pos + length):
            continue
        for tail in _gap_layouts(
            component, pos + length + MPI_BUFFER_LEN, missing - 1, rest
        ):
            yield ((pos, pos + length), *tail)


def _anchor_spans(
    component: _Component, before: _Marker, after: _Marker
) -> list[_AnchorSpan] | str:
    """Every way consecutive timestamps `before` and `after` could bracket
    whole blocks of MPI data (more than one when the missing timestamps
    between them could sit in more than one place) -- or, when they can't,
    why not (a `_LOST_*` outcome). See the module docstring.
    """
    sync_source = _span_sync_source(before, after)
    if sync_source is None:
        return _LOST_UNSYNCED
    gap = after.start - before.end
    min_len, max_len = _MISSING_TIMESTAMP_LEN_RANGE
    for blocks in range(1, _MAX_SPAN_BLOCKS + 1):
        missing, total = blocks - 1, gap - blocks * MPI_BUFFER_LEN
        if min_len * missing <= total <= max_len * missing:
            break
    else:
        return _LOST_LAYOUT
    low, high = _BLOCK_DURATION_RANGE_MS
    duration_ms = after.fields["uptime_ms"] - before.fields["uptime_ms"]
    if not low <= duration_ms / blocks <= high:
        return _LOST_DURATION
    spans = [
        _AnchorSpan(before, after, blocks, gaps, sync_source)
        for gaps in _gap_layouts(component, before.end + MPI_BUFFER_LEN, missing, total)
    ]
    return spans or _LOST_LAYOUT


@dataclass(slots=True)
class _Stream:
    """MPI data pieced together from ranges of file offsets (i.e. with the
    JSON markers between them left out). Bytes outside the component are
    zeros that weren't received.
    """

    data: bytearray = field(default_factory=bytearray)
    have: bytearray = field(default_factory=bytearray)
    run_starts: list[int] = field(default_factory=list[int])  # Stream indexes.
    run_offsets: list[int] = field(default_factory=list[int])  # File offsets.

    def file_offset(self, index: int) -> int:
        run = bisect_right(self.run_starts, index) - 1
        return self.run_offsets[run] + index - self.run_starts[run]


def _stream(component: _Component, runs: list[tuple[int, int]]) -> _Stream:
    stream = _Stream()
    lo, hi = component.base, component.base + len(component.data)
    for start, end in runs:
        stream.run_starts.append(len(stream.data))
        stream.run_offsets.append(start)
        inner_start = min(max(start, lo), end)
        inner_end = max(min(end, hi), inner_start)
        padding = bytes(inner_start - start)
        stream.data += padding + component.data[inner_start - lo : inner_end - lo]
        stream.have += padding + component.have[inner_start - lo : inner_end - lo]
        stream.data += bytes(end - inner_end)
        stream.have += bytes(end - inner_end)
    return stream


@dataclass(slots=True)
class _FrameCandidate:
    stream_start: int
    frame: bytes
    # Bytes of MPI data from the anchor timestamp to the frame's end
    # (negative when the frame comes before it).
    end_from_anchor: int
    first_offset: int  # File offsets of the frame's first and last bytes.
    last_offset: int


def _frames_consistent(candidates: list[_FrameCandidate]) -> bool:
    """Whether every frame passes its CRC, and they're all the same length
    with counters advancing exactly one per frame length of stream.
    """
    first = candidates[0]
    frame_len = len(first.frame)
    first_counter = int.from_bytes(first.frame[4:6], "big")
    for c in candidates:
        if len(c.frame) != frame_len or not _frame_crc_ok(c.frame):
            return False
        frames_apart, misaligned = divmod(
            c.stream_start - first.stream_start, frame_len
        )
        counter = int.from_bytes(c.frame[4:6], "big")
        if misaligned or (counter - first_counter) % 0x10000 != frames_apart % 0x10000:
            return False
    return True


def _frames_in_region(
    component: _Component,
    runs: list[tuple[int, int]],
    *,
    region: tuple[int, int],
    anchor_pos: int,
) -> list[_FrameCandidate] | None:
    """Every fully-received frame in the stream of `runs` whose end falls
    in `region` (stream positions, (start, end]), measured from the anchor
    timestamp's position `anchor_pos` -- or None if they turn out
    inconsistent (see `_frames_consistent`).
    """
    stream = _stream(component, runs)
    candidates: list[_FrameCandidate] = []
    for m in re.finditer(re.escape(MPI_SYNC), stream.data):
        start = m.start()
        if not all(stream.have[start : start + _FRAME_HEADER_LEN]):
            continue
        frame_len = _frame_len_at(stream.data, start)
        if frame_len is None:
            continue
        end = start + frame_len
        if region[0] < end <= region[1] and all(stream.have[start:end]):
            candidates.append(
                _FrameCandidate(
                    stream_start=start,
                    frame=bytes(stream.data[start:end]),
                    end_from_anchor=end - anchor_pos,
                    first_offset=stream.file_offset(start),
                    last_offset=stream.file_offset(end - 1),
                )
            )
    if candidates and not _frames_consistent(candidates):
        return None
    return candidates


def _frames_in_span(
    component: _Component, span: _AnchorSpan
) -> list[_FrameCandidate] | None:
    """Every fully-received frame ending inside `span` -- or None if they
    turn out inconsistent. The stream is led by the tail of the previous
    block, where a frame ending in this span can begin.
    """
    runs = [(span.before.start - _MAX_FRAME_LEN, span.before.start)]
    cursor = span.before.end
    for gap_start, gap_end in span.gaps:
        runs.append((cursor, gap_start))
        cursor = gap_end
    runs.append((cursor, span.after.start))
    lead = _MAX_FRAME_LEN
    return _frames_in_region(
        component,
        runs,
        region=(lead, lead + span.blocks * MPI_BUFFER_LEN),
        anchor_pos=lead,
    )


def _frames_in_any_layout(
    component: _Component, spans: list[_AnchorSpan]
) -> tuple[_AnchorSpan, list[_FrameCandidate]] | str:
    """The frames of the one way of placing the missing timestamps between
    two timestamps (`spans`, one per way) whose frames are consistent --
    or, if several are, of the first, so long as they all agree on every
    frame and its position. Otherwise why not (a `_LOST_*` outcome).
    """
    consistent = [
        (span, candidates)
        for span in spans
        if (candidates := _frames_in_span(component, span)) is not None
    ]
    if not consistent:
        return _LOST_INCONSISTENT
    placements = {
        tuple((c.frame, c.end_from_anchor) for c in candidates)
        for _, candidates in consistent
    }
    if len(placements) > 1:
        return _LOST_LAYOUT
    return consistent[0]


@dataclass(slots=True, frozen=True)
class _Fit:
    """A line through a run of consecutive timestamps: `uptime_ms` against
    the number of blocks of MPI data since the run's first timestamp.
    """

    block_of: dict[int, int]  # Timestamp's file offset -> its block number.
    intercept_ms: float
    ms_per_block: float

    @property
    def ms_per_byte(self) -> float:
        return self.ms_per_block / MPI_BUFFER_LEN

    def uptime_at(self, marker: _Marker) -> float:
        return self.intercept_ms + self.ms_per_block * self.block_of[marker.start]


def _runs(pairs: list[list[_AnchorSpan]]) -> list[list[list[_AnchorSpan]]]:
    """`pairs` split into runs of consecutive timestamps: each pair's second
    timestamp is the next one's first.
    """
    runs: list[list[list[_AnchorSpan]]] = []
    for spans in pairs:
        if runs and runs[-1][-1][0].after is spans[0].before:
            runs[-1].append(spans)
        else:
            runs.append([spans])
    return runs


def _fit_run(run: list[list[_AnchorSpan]]) -> _Fit | None:
    """The line through `run`'s timestamps (Theil-Sen: the median of the
    slopes between every two, so a few late timestamps don't tilt it), if
    there are enough of them and it holds up -- see the module docstring.
    Workaround for timestamps written late:
    https://github.com/CalgaryToSpace/CTS-SAT-1-OBC-Firmware/issues/696
    """
    markers = [run[0][0].before, *(spans[0].after for spans in run)]
    if len(markers) < _MIN_FIT_TIMESTAMPS:
        return None
    blocks = [0]
    for spans in run:
        blocks.append(blocks[-1] + spans[0].blocks)
    points = [(k, m.fields["uptime_ms"]) for k, m in zip(blocks, markers, strict=True)]
    slope = statistics.median(
        (u2 - u1) / (k2 - k1) for (k1, u1), (k2, u2) in combinations(points, 2)
    )
    intercept = statistics.median(u - slope * k for k, u in points)
    residuals = [u - (intercept + slope * k) for k, u in points]
    on_time = sum(abs(r) <= FIT_ON_TIME_MS for r in residuals)
    low, high = _BLOCK_DURATION_RANGE_MS
    if (
        not low <= slope <= high
        or min(residuals) < -FIT_MAX_EARLY_MS
        or 2 * on_time < len(residuals)
    ):
        return None
    return _Fit(
        block_of={m.start: k for k, m in zip(blocks, markers, strict=True)},
        intercept_ms=intercept,
        ms_per_block=slope,
    )


def _timed_spans(
    component: _Component, markers: list[_Marker]
) -> tuple[
    list[tuple[_AnchorSpan, list[_FrameCandidate], _Timing]],
    dict[int, str],
    dict[int, _Fit],
]:
    """Every anchor span in `component` that holds up, with its frames and
    how they're timed; for every pair of consecutive timestamps (keyed by
    the first's file offset), `_TIMED` or why its frames can't be timed by
    it (a `_LOST_*` outcome); and the fit each fitted timestamp is part of
    (keyed by its file offset).
    """
    outcomes: dict[int, str] = {}
    pairs: list[list[_AnchorSpan]] = []
    for before, after in pairwise(markers):
        if not (before.is_timestamp and after.is_timestamp):
            continue
        spans = _anchor_spans(component, before, after)
        if isinstance(spans, str):
            outcomes[before.start] = spans
        else:
            pairs.append(spans)

    fit_of: dict[int, _Fit] = {}
    for run in _runs(pairs):
        if (fit := _fit_run(run)) is not None:
            fit_of.update(dict.fromkeys(fit.block_of, fit))
    _drop_unusual_durations(pairs, markers, outcomes, fitted=fit_of.keys())

    timed: list[tuple[_AnchorSpan, list[_FrameCandidate], _Timing]] = []
    for spans in pairs:
        result = _frames_in_any_layout(component, spans)
        if isinstance(result, str):
            outcomes[spans[0].before.start] = result
        else:
            outcomes[spans[0].before.start] = _TIMED
            span, candidates = result
            timed.append(
                (span, candidates, _span_timing(span, fit_of.get(span.before.start)))
            )
    return timed, outcomes, fit_of


def _drop_unusual_durations(
    pairs: list[list[_AnchorSpan]],
    markers: list[_Marker],
    outcomes: dict[int, str],
    *,
    fitted: Collection[int],
) -> None:
    """Take every pair of timestamps whose per-block duration is more than
    `BLOCK_DURATION_TOLERANCE` off its recording's median out of `pairs`,
    as `_LOST_DURATION` in `outcomes` -- unless it's timed by a fit (its
    first timestamp's file offset in `fitted`), which a late timestamp
    doesn't throw off. (An unusual duration is almost always a late
    timestamp: https://github.com/CalgaryToSpace/CTS-SAT-1-OBC-Firmware/issues/696)
    Each recording (the spans after one `mpi_start`
    header) has its own median: one file can hold several, at different
    integration periods, so data rates.
    """
    header_starts = [m.start for m in markers if m.is_header]
    by_recording: dict[int, list[tuple[list[_AnchorSpan], float]]] = defaultdict(list)
    for spans in pairs:
        recording = bisect_right(header_starts, spans[0].before.start)
        by_recording[recording].append((spans, spans[0].duration_ms / spans[0].blocks))
    for recording_pairs in by_recording.values():
        if len(recording_pairs) < _MIN_SPANS_FOR_MEDIAN:
            continue
        median = statistics.median(duration for _, duration in recording_pairs)
        for spans, duration in recording_pairs:
            if spans[0].before.start in fitted:
                continue
            if abs(duration - median) > BLOCK_DURATION_TOLERANCE * median:
                outcomes[spans[0].before.start] = _LOST_DURATION
                pairs.remove(spans)


def _extrapolation_anchors(
    markers: list[_Marker], pair_outcomes: dict[int, str]
) -> Iterator[tuple[_Marker, int, bool]]:
    """(timestamp, direction, whether it's the recording's first block) for
    every block next to a timestamp that's bracketed by nothing else
    received: direction 1 for the block after the timestamp, -1 for the
    one before it. A block whose other timestamp was received but didn't
    make a span with this one (other than for too many timestamps missing
    in between) is left alone, as the timestamps themselves are suspect.
    """
    for i, marker in enumerate(markers):
        if not marker.is_timestamp:
            continue
        prev = markers[i - 1] if i > 0 else None
        nxt = markers[i + 1] if i + 1 < len(markers) else None
        if nxt is None or (
            nxt.start > marker.end + MPI_BUFFER_LEN
            and pair_outcomes.get(marker.start) in _OPEN_PAIR_OUTCOMES
        ):
            yield marker, 1, False
        if prev is None or (
            prev.end < marker.start - MPI_BUFFER_LEN
            and pair_outcomes.get(prev.start) in _OPEN_PAIR_OUTCOMES
        ):
            yield marker, -1, False
        elif prev.is_header and prev.end == marker.start - MPI_BUFFER_LEN:
            yield marker, -1, True


def _extrapolation_region(anchor: _Marker, direction: int) -> tuple[int, int]:
    """The file offsets [start, end) of the block next to `anchor`."""
    if direction > 0:
        return anchor.end, anchor.end + MPI_BUFFER_LEN
    return anchor.start - MPI_BUFFER_LEN, anchor.start


def _frame_config(frame: bytes) -> tuple[int, int]:
    """(frame length, integration period): what sets the MPI's data rate."""
    return len(frame), int.from_bytes(frame[18:20], "big")


@dataclass(slots=True, frozen=True)
class _Timing:
    """How a run of frames' collection times are worked out: from where
    each one ends relative to an anchor timestamp, at a steady data rate.
    The anchor's times are its own -- or, for a fitted run, where the fit
    puts it.
    """

    method: str
    anchor_uptime_ms: float
    anchor_epoch_ms: float
    anchor_since_sync_ms: float
    ms_per_byte: float
    sync_source: str
    span_blocks: int | None
    before_at: datetime | None
    after_at: datetime | None


def _anchor_times(marker: _Marker, fit: _Fit | None) -> tuple[float, float, float]:
    """(uptime_ms, epoch ms, ms since sync) of `marker`: its own, or moved
    onto `fit`'s line (all three alike: no resync within a fitted run).
    """
    fields = _timestamp_fields(marker)
    assert fields is not None  # Checked when its span was made.
    uptime, epoch_ms, _, since_sync = fields
    shift = 0.0 if fit is None else fit.uptime_at(marker) - uptime
    return uptime + shift, epoch_ms + shift, since_sync + shift


def _span_timing(span: _AnchorSpan, fit: _Fit | None) -> _Timing:
    uptime, epoch_ms, since_sync = _anchor_times(span.before, fit)
    return _Timing(
        method=_INTERPOLATED if fit is None else _FITTED,
        anchor_uptime_ms=uptime,
        anchor_epoch_ms=epoch_ms,
        anchor_since_sync_ms=since_sync,
        ms_per_byte=span.ms_per_byte if fit is None else fit.ms_per_byte,
        sync_source=span.sync_source,
        span_blocks=span.blocks,
        before_at=_epoch_ms_to_datetime(span.before.fields["timestamp_ms"]),
        after_at=_epoch_ms_to_datetime(span.after.fields["timestamp_ms"]),
    )


def _extrapolated_rows(
    component: _Component,
    anchor: _Marker,
    direction: int,
    ms_per_byte_by_config: dict[tuple[int, int], float],
    fit: _Fit | None,
) -> list[dict[str, Any]] | str:
    """Output rows for the frames in the block next to `anchor` (see
    `_extrapolation_anchors`), timed by the fit `anchor` is part of, if
    any, or else from it at the data rate measured across all anchor spans
    -- or why they can't be (a `_LOST_*` outcome).
    """
    sync_source = _synced_source(anchor)
    if sync_source is None:
        return _LOST_UNSYNCED
    if direction > 0:
        # Led by the previous block's tail, as in `_frames_in_span`.
        lead = _MAX_FRAME_LEN
        runs = [
            (anchor.start - lead, anchor.start),
            (anchor.end, anchor.end + MPI_BUFFER_LEN),
        ]
        region, anchor_pos = (lead, lead + MPI_BUFFER_LEN), lead
    else:
        # A frame straddling the block's start would have the previous
        # (never-received) timestamp wedged in it, so it isn't looked for.
        runs = [(anchor.start - MPI_BUFFER_LEN, anchor.start)]
        region, anchor_pos = (0, MPI_BUFFER_LEN), MPI_BUFFER_LEN
    candidates = _frames_in_region(
        component, runs, region=region, anchor_pos=anchor_pos
    )
    if candidates is None:
        return _LOST_INCONSISTENT
    if not candidates:
        return []
    ms_per_byte = (
        ms_per_byte_by_config.get(_frame_config(candidates[0].frame))
        if fit is None
        else fit.ms_per_byte
    )
    if ms_per_byte is None:
        return _LOST_NO_RATE
    anchor_at = _epoch_ms_to_datetime(anchor.fields["timestamp_ms"])
    uptime, epoch_ms, since_sync = _anchor_times(anchor, fit)
    timing = _Timing(
        method=_EXTRAPOLATED if fit is None else _FITTED,
        anchor_uptime_ms=uptime,
        anchor_epoch_ms=epoch_ms,
        anchor_since_sync_ms=since_sync,
        ms_per_byte=ms_per_byte,
        sync_source=sync_source,
        span_blocks=None,
        before_at=anchor_at if direction > 0 else None,
        after_at=None if direction > 0 else anchor_at,
    )
    return _frame_rows(component, timing, candidates)


def _frame_rows(
    component: _Component, timing: _Timing, candidates: list[_FrameCandidate]
) -> list[dict[str, Any]]:
    """Output rows for `candidates`, timed by `timing`."""
    uptime, epoch_ms = timing.anchor_uptime_ms, timing.anchor_epoch_ms
    since_sync = timing.anchor_since_sync_ms
    rows: list[dict[str, Any]] = []
    for c in candidates:
        offset_ms = c.end_from_anchor * timing.ms_per_byte
        covering = component.chunks_covering(c.first_offset, c.last_offset + 1)
        sightings = [s for chunk in covering for s in chunk.sightings]
        received = [s.received_at for s in sightings if s.received_at is not None]
        rows.append(
            {
                "collected_at": _epoch_ms_to_datetime(epoch_ms + offset_ms),
                "obc_uptime_ms": round(uptime + offset_ms),
                "ms_since_time_sync": round(since_sync + offset_ms),
                "time_sync_source": timing.sync_source,
                "timing_method": timing.method,
                "anchor_span_blocks": timing.span_blocks,
                "anchor_before_at": timing.before_at,
                "anchor_after_at": timing.after_at,
                **_parse_frame(c.frame),
                "file_path": component.file_path,
                "file_offset": c.first_offset,
                "first_received_at": min(received, default=None),
                "last_received_at": max(received, default=None),
                "times_received": min(
                    len({s.packet_id for s in chunk.sightings}) for chunk in covering
                ),
                "packet_ids": orjson.dumps(
                    sorted({s.packet_id for s in sightings})
                ).decode(),
                "_frame": c.frame,
            }
        )
    return rows


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _epoch_ms_to_datetime(epoch_ms: float) -> datetime:
    return _EPOCH + timedelta(milliseconds=epoch_ms)


def compute_mpi_frames(
    decoded_packets: pl.DataFrame, chunk_attributions: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Pure computation: `everything_decoded` -> one row per MPI frame
    recovered from bulk file downlinks, with its collection time.

    Args:
        decoded_packets: `everything_decoded.parquet`, as written by step 3.
        chunk_attributions: step 7's `bulk_chunk_attributions.parquet`
            (`packet_id`, `file_path` and `in_file` are used). None (or
            empty) to link every chunk by its content alone.

    Returns:
        One row per frame, oldest first -- see the module docstring for how
        frames are recovered and timed, and `_OUTPUT_SCHEMA` for the
        columns.
    """
    return compute_mpi_frames_with_outcomes(decoded_packets, chunk_attributions)[0]


def compute_mpi_frames_with_outcomes(
    decoded_packets: pl.DataFrame, chunk_attributions: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`compute_mpi_frames`, plus a table of what became of every distinct
    CRC-valid frame received: how many were kept (and how they were
    timed), and how many were dropped, for each reason.
    """
    if decoded_packets.is_empty():
        return pl.DataFrame(schema=_OUTPUT_SCHEMA), _outcome_table(Counter())
    rows, _tally, outcomes = _compute_rows(
        decoded_packets, _file_of(chunk_attributions)
    )
    return _rows_to_df(rows), _outcome_table(outcomes)


def _file_of(chunk_attributions: pl.DataFrame | None) -> dict[str, str]:
    """Packet ID -> the file step 7 put its bytes into."""
    if chunk_attributions is None or chunk_attributions.is_empty():
        return {}
    in_file = chunk_attributions.filter(pl.col("in_file"))
    return dict(zip(in_file["packet_id"], in_file["file_path"], strict=True))


def _rows_to_df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=_OUTPUT_SCHEMA)
    frames = pl.DataFrame(
        rows, schema_overrides=_OUTPUT_SCHEMA, infer_schema_length=None
    ).sort("collected_at", "file_offset")
    return assign_mpi_collections(frames).select(
        pl.col(name).cast(dtype) for name, dtype in _OUTPUT_SCHEMA.items()
    )


def assign_mpi_collections(frames: pl.DataFrame) -> pl.DataFrame:
    """`frames` (any table with `collected_at` and `frame_counter`), sorted
    by `collected_at`, with the MPI collection each frame is in, identified
    by the collection's first frame: `collection_started_at` and
    `collection_first_frame_counter`.

    A new collection starts at the first frame, and then at the first frame
    `MPI_COLLECTION_MAX_DURATION` or more after the current collection's
    first, or with a lower counter than the frame before it: a new
    recording (the counter restarts at 0 on each one), or the counter
    wrapping around. A drop of up to `_MAX_OUT_OF_ORDER_FRAMES` within
    `_MAX_OUT_OF_ORDER_TIME` doesn't count -- that's timing jitter, not a
    reset.
    """
    frames = frames.sort("collected_at", maintain_order=True)
    times = frames["collected_at"].to_list()
    counters = frames["frame_counter"].to_list()
    starts: list[int] = []
    start = 0
    for i in range(len(times)):
        drop = counters[i - 1] - counters[i] if i else 0
        if i and (
            times[i] - times[start] >= MPI_COLLECTION_MAX_DURATION
            or drop > _MAX_OUT_OF_ORDER_FRAMES
            or (drop > 0 and times[i] - times[i - 1] > _MAX_OUT_OF_ORDER_TIME)
        ):
            start = i
        starts.append(start)
    first = pl.Series(starts, dtype=pl.UInt32)
    return frames.with_columns(
        collection_started_at=frames["collected_at"].gather(first),
        collection_first_frame_counter=frames["frame_counter"].gather(first),
    )


def _outcome_table(outcomes: Counter[str]) -> pl.DataFrame:
    """One row per outcome: kept ones first, then the biggest losses."""
    ordered = sorted(
        outcomes.items(),
        key=lambda item: (not item[0].startswith("kept"), -item[1], item[0]),
    )
    return pl.DataFrame(
        {
            "outcome": [outcome for outcome, _ in ordered],
            "frames": [frames for _, frames in ordered],
        },
        schema={"outcome": pl.String, "frames": pl.Int64},
    ).with_columns(percent=(pl.col("frames") * 100 / pl.col("frames").sum()).round(1))


def _received_frames(component: _Component, markers: list[_Marker]) -> dict[bytes, int]:
    """Every fully-received, CRC-valid frame anywhere in `component`, timed
    or not (with its fully-received JSON markers carved out), and the file
    offset of its last byte.
    """
    frames: dict[bytes, int] = {}
    for _, frame, last_offset in _iter_received_frames(component, markers):
        frames.setdefault(frame, last_offset)
    return frames


def _iter_received_frames(
    component: _Component, markers: list[_Marker]
) -> Iterator[tuple[int, bytes, int]]:
    """`_received_frames`, in file order, each with the file offsets of its
    first and last bytes.
    """
    runs: list[tuple[int, int]] = []
    cursor = component.base
    for m in markers:
        runs.append((cursor, m.start))
        cursor = m.end
    runs.append((cursor, component.base + len(component.data)))
    stream = _stream(component, runs)
    for m in re.finditer(re.escape(MPI_SYNC), stream.data):
        start = m.start()
        frame_len = _frame_len_at(stream.data, start)
        if frame_len is None or start + frame_len > len(stream.data):
            continue
        if not all(stream.have[start : start + frame_len]):
            continue
        frame = bytes(stream.data[start : start + frame_len])
        if _frame_crc_ok(frame):
            yield (
                stream.file_offset(start),
                frame,
                stream.file_offset(start + frame_len - 1),
            )


@dataclass(slots=True, frozen=True)
class _EdgeFrame:
    """A component's first or last CRC-valid frame."""

    offset: int  # File offset of its first byte.
    frame: bytes

    @property
    def counter(self) -> int:
        return int.from_bytes(self.frame[4:6], "big")


@dataclass(slots=True)
class _Piece:
    """A stretch of a component, as a candidate for joining by frame
    counter: a whole component of no file, or one received run of a file's
    (see `_pieces`).
    """

    index: int  # Into the list of components.
    start: int  # File offsets, end exclusive.
    end: int
    first: _EdgeFrame
    last: _EdgeFrame
    received_ats: list[datetime]  # Sorted.


def _received_runs(component: _Component) -> list[tuple[int, int]]:
    """Every maximal run of received bytes in `component`, as file offsets
    [start, end).
    """
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for pos, have in enumerate(component.have):
        if have and start is None:
            start = pos
        elif not have and start is not None:
            runs.append((component.base + start, component.base + pos))
            start = None
    if start is not None:
        runs.append((component.base + start, component.base + len(component.have)))
    return runs


def _pieces(index: int, component: _Component) -> list[_Piece]:
    """`component`'s pieces: the whole of it if of no file (as its content
    linked it, gaps and all), else each received run of it -- so that a
    piece of no file can be joined into a gap in a file.
    """
    end = component.base + len(component.data)
    ranges = (
        [(component.base, end)]
        if component.file_path is None
        else _received_runs(component)
    )
    frames = list(_iter_received_frames(component, _find_markers(component)))
    pieces: list[_Piece] = []
    for start, stop in ranges:
        lo = bisect_left(frames, start, key=lambda f: f[0])
        hi = bisect_left(frames, stop, key=lambda f: f[2])
        if lo >= hi:
            continue
        (first_offset, first, _), (last_offset, last, _) = frames[lo], frames[hi - 1]
        pieces.append(
            _Piece(
                index=index,
                start=start,
                end=stop,
                first=_EdgeFrame(first_offset, first),
                last=_EdgeFrame(last_offset, last),
                received_ats=sorted(
                    s.received_at
                    for chunk in component.chunks_covering(start, stop)
                    for s in chunk.sightings
                    if s.received_at is not None
                ),
            )
        )
    return pieces


def _counters_line_up(before: _EdgeFrame, after: _EdgeFrame) -> bool:
    """Whether frame `after` is the frame its counter says it is, counting
    on from frame `before` in one steady MPI stream: the same frame length
    and integration period, and exactly one frame length of data per
    counter step between them, give or take a plausible JSON timestamp per
    `MPI_BUFFER_LEN` of data.
    """
    if _frame_config(before.frame) != _frame_config(after.frame):
        return False
    frames_apart = (after.counter - before.counter) % 0x10000
    data_len = frames_apart * len(before.frame)
    marker_len = after.offset - before.offset - data_len
    min_len, max_len = _MISSING_TIMESTAMP_LEN_RANGE
    # However the stream lines up with the buffers, this much data crosses
    # one of two numbers of buffer boundaries.
    whole_buffers = data_len // MPI_BUFFER_LEN
    return frames_apart > 0 and any(
        min_len * markers <= marker_len <= max_len * markers
        for markers in (whole_buffers, whole_buffers + 1)
    )


def _received_in_same_pass(first: _Piece, second: _Piece) -> bool:
    """Whether a copy of each was received within `SAME_PASS_MAX_SECONDS`
    of a copy of the other.
    """
    window = timedelta(seconds=SAME_PASS_MAX_SECONDS)
    times = first.received_ats
    for at in second.received_ats:
        i = bisect_left(times, at - window)
        if i < len(times) and times[i] <= at + window:
            return True
    return False


def _counter_links(pieces: list[_Piece]) -> Iterator[tuple[int, int] | None]:
    """(component, component) indexes for each piece joined to the next
    piece in its file by frame counter, or None for each piece with more
    than one candidate -- see the module docstring.
    """
    pieces = sorted(pieces, key=lambda p: p.start)
    starts = [p.start for p in pieces]
    for piece in pieces:
        candidates: list[_Piece] = []
        for other in pieces[bisect_left(starts, piece.end) :]:
            if other.first.offset - piece.last.offset > COUNTER_LINK_MAX_GAP_BYTES:
                break
            if _counters_line_up(piece.last, other.first) and _received_in_same_pass(
                piece, other
            ):
                candidates.append(other)
        if not candidates:
            continue
        # Pieces further on that line up too are just later parts of the
        # same file -- but not ones overlapping the nearest.
        nearest = candidates[0]
        if any(other.start < nearest.end for other in candidates[1:]):
            yield None
            continue
        yield piece.index, nearest.index


def _join_by_counters(
    components: list[_Component], tally: Counter[str]
) -> list[_Component]:
    """`components`, with those separated by a never-received gap joined by
    frame counter -- by the same rule as content links: of no file to each
    other, or into the one file they join -- see the module docstring.
    Tallies each link in `tally`.
    """
    pieces = [
        piece
        for i, component in enumerate(components)
        for piece in _pieces(i, component)
    ]
    links: list[tuple[int, int]] = []
    for link in _counter_links(pieces):
        if link is None:
            tally["ambiguous_frame_counter"] += 1
        elif link[0] != link[1]:  # Not two runs of one file.
            links.append(link)
            tally["frame_counter"] += 1

    joined: list[_Component] = []
    for path, members in _merge_into_files(
        [c.file_path for c in components], links, tally
    ):
        if len(members) == 1:
            joined.append(components[members[0]])
        else:
            chunks = [chunk for i in members for chunk in components[i].chunks]
            joined.append(_assemble(chunks, path))
    return joined


def _keep_best(best: dict[bytes, dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    """Add `rows` to `best` (frame bytes -> row), keeping one row per frame:
    fitted over interpolated over extrapolated, then the narrowest span,
    then one of a file's, then earliest.
    """

    def preference(row: dict[str, Any]) -> tuple[int, int, bool, datetime]:
        return (
            list(_KEPT_BY_METHOD).index(row["timing_method"]),
            row["anchor_span_blocks"] or 0,
            row["file_path"] is None,
            row["collected_at"],
        )

    for row in rows:
        frame = row.pop("_frame")
        current = best.get(frame)
        if current is None or preference(row) < preference(current):
            best[frame] = row


def _measured_ms_per_byte(
    rates: dict[tuple[int, int], list[float]],
) -> dict[tuple[int, int], float]:
    """The median MPI data rate over all anchor spans, per frame config.
    (A single span's rate is off by up to a few % from timestamp jitter.)
    """
    measured: dict[tuple[int, int], float] = {}
    for (frame_len, integration_period), span_rates in sorted(rates.items()):
        measured[frame_len, integration_period] = statistics.median(span_rates)
        logger.info(
            f"Measured MPI frame period: "
            f"{measured[frame_len, integration_period] * frame_len:.2f} ms "
            f"(median of {len(span_rates):,} anchor spans), for {frame_len}-byte "
            f"frames at integration period {integration_period}."
        )
    return measured


def _compute_rows(
    decoded_packets: pl.DataFrame, file_of: dict[str, str]
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    """(output rows, link/anchor stats, frames per outcome)."""
    chunks = _load_chunks(decoded_packets, file_of)
    if not chunks:
        return [], Counter(), Counter()
    tally: Counter[str] = Counter()
    components = _components(chunks, tally)
    tally["chunks"] = len(chunks)
    tally["components"] = len(components)
    markers = [_find_markers(component) for component in components]

    # Interpolate between pairs of timestamps first: the data rate they
    # measure is what frames near a lone timestamp are timed by.
    best: dict[bytes, dict[str, Any]] = {}
    rates: dict[tuple[int, int], list[float]] = defaultdict(list)
    pair_outcomes: list[dict[int, str]] = []
    fits: list[dict[int, _Fit]] = []
    for component, component_markers in zip(components, markers, strict=True):
        tally["conflicting_bytes"] += component.conflicting_bytes
        timed, outcomes, fit_of = _timed_spans(component, component_markers)
        pair_outcomes.append(outcomes)
        fits.append(fit_of)
        tally["fits"] += len({id(fit) for fit in fit_of.values()})
        for _span, candidates, timing in timed:
            tally["spans"] += 1
            if candidates:
                rates[_frame_config(candidates[0].frame)].append(timing.ms_per_byte)
            _keep_best(best, _frame_rows(component, timing, candidates))
    ms_per_byte_by_config = _measured_ms_per_byte(rates)

    lost: dict[bytes, str] = {}
    for component, component_markers, outcomes, fit_of in zip(
        components, markers, pair_outcomes, fits, strict=True
    ):
        # File offset ranges [start, end) a lost frame's last byte can fall
        # in, with why it was lost -- the last one that matches wins.
        why_lost = [
            (before.end, after.start, outcomes[before.start])
            for before, after in pairwise(component_markers)
            if outcomes.get(before.start, _TIMED) != _TIMED
        ]
        for anchor, direction, first_block in _extrapolation_anchors(
            component_markers, outcomes
        ):
            result = _extrapolated_rows(
                component,
                anchor,
                direction,
                ms_per_byte_by_config,
                fit_of.get(anchor.start),
            )
            if isinstance(result, list):
                tally["extrapolated_blocks"] += 1
                _keep_best(best, result)
                continue
            if first_block and result == _LOST_INCONSISTENT:
                result = _LOST_STALE_FIRST_BLOCK
            why_lost.append((*_extrapolation_region(anchor, direction), result))

        default = (
            _LOST_TOO_FAR
            if any(m.is_timestamp for m in component_markers)
            else _LOST_NO_TIMESTAMP
        )
        for frame, last_offset in _received_frames(
            component, component_markers
        ).items():
            reasons = [r for lo, hi, r in why_lost if lo <= last_offset < hi]
            lost.setdefault(frame, reasons[-1] if reasons else default)

    outcomes_count: Counter[str] = Counter(
        _KEPT_BY_METHOD[row["timing_method"]] for row in best.values()
    )
    outcomes_count.update(reason for frame, reason in lost.items() if frame not in best)
    # A frame straddling a never-received timestamp is only found once
    # that timestamp is carved out by position, so `best` can have frames
    # `lost` doesn't.
    tally["frames_received"] = outcomes_count.total()
    return list(best.values()), tally, outcomes_count


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    """Write `df` to `path` via a temp file + rename, so a crash mid-write
    can't leave a truncated/corrupt parquet file at `path`.
    """
    tmp_path = path.with_suffix(".tmp")
    df.write_parquet(tmp_path)
    tmp_path.replace(path)


def run(*, data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Recompute `mpi_frames.parquet` from steps 3 and 7's outputs.

    Reads `everything_decoded.parquet` and `bulk_chunk_attributions.parquet`
    from `data_dir` (where steps 3 and 7 write them) and writes the result
    back into the same directory -- parquet-in-parquet-out, no database
    involved.
    """
    decoded_path = data_dir / step_3_pipeline.OUTPUT_FILENAME
    attributions_path = data_dir / step_7_pipeline.CHUNK_ATTRIBUTIONS_OUTPUT_FILENAME
    for path, step in ((decoded_path, "step_3"), (attributions_path, "step_7")):
        if not path.exists():
            msg = f"{path} not found -- run {step} first."
            raise FileNotFoundError(msg)

    logger.info(f"Reading {decoded_path}")
    bulk_packets = (
        pl.scan_parquet(decoded_path)
        .filter(pl.col("packet_type") == "BULK_FILE_DOWNLINK")
        .select(
            "packet_id",
            "packet_type",
            "csp_crc_valid",
            "received_at",
            "received_at_source",
            "decoders",
            "observation_ids",
            "bulk_file_offset",
            "bulk_data_hex",
        )
        .collect()
    )
    logger.info(f"Reading {attributions_path}")
    chunk_attributions = pl.read_parquet(
        attributions_path, columns=["packet_id", "file_path", "in_file"]
    )
    rows, tally, outcomes = _compute_rows(bulk_packets, _file_of(chunk_attributions))
    result_df = _rows_to_df(rows)

    out_path = data_dir / OUTPUT_FILENAME
    _write_parquet_atomic(result_df, out_path)
    logger.info(f"MPI chunk linking/anchoring stats: {dict(sorted(tally.items()))}")
    received = tally["frames_received"]
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
        fmt_str_lengths=100,
        tbl_width_chars=200,
    ):
        logger.info(
            f"What became of the {received:,} distinct CRC-valid MPI frames "
            f"received:\n{_outcome_table(outcomes)}"
        )
    utilized = f"{result_df.height / received:.1%}" if received else "n/a"
    logger.info(
        f"Done. {plural(result_df.height, 'MPI frame')} written to {out_path}, from "
        f"{plural(tally['spans'], 'anchor span')} and {tally['extrapolated_blocks']:,} "
        f"block(s) extrapolated from one timestamp. Quality: "
        f"{result_df.height:,} / {received:,} = {utilized} of the distinct "
        f"CRC-valid MPI frames received were timed and kept, "
        f"{result_df['file_path'].is_not_null().sum():,} of them from files "
        f"step 7 attributed their chunks to."
    )
