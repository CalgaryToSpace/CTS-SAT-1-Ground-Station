"""One MPI collection's frames as a long strip image, for the MPI Data page:
one column per frame (in frame counter order, a blank column for each
frame missing by its counter), the detector's pixels down it coloured by
intensity, and a band under them for each of the frames' housekeeping
fields (board temperature, inner dome voltage, ...), coloured by value.

Pure data layer: no NiceGUI/rendering concerns live here, just polars,
numpy and Pillow -- see `mpi_collections.py` for the collections table's.
"""

from __future__ import annotations

__all__ = [
    "BANDS",
    "BAND_HEIGHT",
    "CLEANED_MODE_COLUMNS",
    "INTENSITY_GRADIENT_CSS",
    "MOMENT_MODE_COLUMNS",
    "STRENGTH_MODE_COLUMNS",
    "TILE_WIDTH",
    "VALUE_GRADIENT_CSS",
    "Band",
    "BandRange",
    "IntensityMode",
    "IntensityRange",
    "MpiStrip",
    "PreparedFrames",
    "StripColumn",
    "column_count",
    "load_collection_frames",
    "prepare_frames",
    "render_prepared",
    "render_strip",
]

import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl
from PIL import Image

from cts1_mo_tools.cts1_processing_pipeline.step_6_extract_mpi_frames import (
    pipeline as step_6_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_8_summarize_mpi_collections import (
    pipeline as step_8_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_9_clean_mpi_frames import (
    pipeline as step_9_pipeline,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime
    from pathlib import Path

    import numpy.typing as npt

# What each pixel's colour shows: its raw value; its value after step 1, 2
# or 3 of simple_sat_ops' cleaning, or after its night reference cleaning,
# against a background fitted each run or a stored one; or its raw counts
# with the instrument's re-zeroing undone, alone or minus that pixel's median
# over the collection -- which takes out each pixel's own baseline, so a
# signal stands out from the background (from step 9 -- see
# `step_9_clean_mpi_frames.cleaning`, `.night_reference`,
# `.fixed_calibration` and `.levels_restored`).
IntensityMode = Literal[
    "raw",
    "clean_step_1",
    "clean_step_2",
    "clean_step_3",
    "clean_night_reference",
    "clean_fixed_calibration",
    "levels_restored",
    "levels_restored_minus_median",
]
# The step 9 column each cleaned mode shows.
CLEANED_MODE_COLUMNS: dict[IntensityMode, str] = dict(
    zip(
        (
            "clean_step_1",
            "clean_step_2",
            "clean_step_3",
            "clean_night_reference",
            "clean_fixed_calibration",
            "levels_restored",
        ),
        (
            *step_9_pipeline.CLEANED_PIXEL_COLUMNS,
            step_9_pipeline.NIGHT_REFERENCE_COLUMN,
            step_9_pipeline.FIXED_CALIBRATION_COLUMN,
            step_9_pipeline.LEVELS_RESTORED_COLUMN,
        ),
        strict=True,
    )
)
# The step 9 signal moment column for each mode that has one.
MOMENT_MODE_COLUMNS: dict[IntensityMode, str] = {
    "levels_restored_minus_median": step_9_pipeline.MOMENT_COLUMNS[
        step_9_pipeline.LEVELS_RESTORED_COLUMN
    ],
    "clean_night_reference": step_9_pipeline.MOMENT_COLUMNS[
        step_9_pipeline.NIGHT_REFERENCE_COLUMN
    ],
    "clean_fixed_calibration": step_9_pipeline.MOMENT_COLUMNS[
        step_9_pipeline.FIXED_CALIBRATION_COLUMN
    ],
}
# And the column of its moment's signal strength.
STRENGTH_MODE_COLUMNS: dict[IntensityMode, str] = {
    "levels_restored_minus_median": step_9_pipeline.STRENGTH_COLUMNS[
        step_9_pipeline.LEVELS_RESTORED_COLUMN
    ],
    "clean_night_reference": step_9_pipeline.STRENGTH_COLUMNS[
        step_9_pipeline.NIGHT_REFERENCE_COLUMN
    ],
    "clean_fixed_calibration": step_9_pipeline.STRENGTH_COLUMNS[
        step_9_pipeline.FIXED_CALIBRATION_COLUMN
    ],
}
# The values mapped onto the colour scale's ends: the 1st to 99.5th
# percentile of the typical frames' pixels, or the full range. A frame isn't
# typical when its mean is more than `_TYPICAL_FRAME_MADS` median absolute
# deviations from the median frame's: the detector warming up at the start
# of each recording (its first ~78 frames read ~4x the background), or a
# strong signal. Those then show at the top of the scale, rather than
# washing every other frame out to the bottom of it.
IntensityRange = Literal["typical", "full"]
_PERCENTILE_RANGE = (1.0, 99.5)
_TYPICAL_FRAME_MADS = 10.0


@dataclass(frozen=True, slots=True)
class Band:
    """A housekeeping field of `mpi_frames.parquet`, shown as a band of colour
    under the detector's pixels.
    """

    column: str
    label: str
    unit: str
    format: str


BANDS: tuple[Band, ...] = (
    Band("board_temperature_c", "Board temperature", "°C", ".1f"),
    Band("inner_dome_voltage_v", "Inner dome voltage", "V", ".2f"),
    Band("inner_dome_voltage_setting", "Inner dome setting", "", ".0f"),
    Band("inner_dome_scan_index", "Inner dome scan index", "", ".0f"),
    Band("integration_period", "Integration period", "", ".0f"),
    Band("times_received", "Times received", "", ".0f"),
)

# Layout, in image pixels (at 1 image pixel per frame across).
_PIXEL_ROW_HEIGHT = 4
_DETECTOR_GAP = 10
BAND_HEIGHT = 16
_BAND_GAP = 4
# Blank columns between two frame collections merged into one collection --
# two recordings in one file, whose counters each start again from 0.
_SEPARATOR_COLUMNS = 8
# Browsers struggle with images much wider than this.
_MAX_WIDTH = 32_767
# A strip's split into images (tiles) at most this wide: a GPU-composited
# browser (e.g. Chrome) can't upload an image wider than its maximum texture
# size (often 16,384 px) to the GPU, so it falls back to decoding and
# resampling it in software on every repaint -- unusably slow for a long
# collection. Well under that, so a tile stays cheap to draw.
TILE_WIDTH = 4096

_MISSING_RGBA = (128, 128, 128, 80)
_NO_VALUE_RGBA = (128, 128, 128, 40)


def _gradient(stops: tuple[str, ...]) -> npt.NDArray[np.uint8]:
    """A 256-entry RGB lookup table, evenly interpolated between `stops`."""
    rgb = np.array(
        [[int(stop[i : i + 2], 16) for i in (1, 3, 5)] for stop in stops], dtype=float
    )
    positions = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, 256)
    return (
        np.stack(
            [np.interp(t, positions, rgb[:, channel]) for channel in range(3)], axis=1
        )
        .round()
        .astype(np.uint8)
    )


# Approximations of matplotlib's "inferno" (dark to bright, for intensity)
# and "viridis" (for the housekeeping values, so they don't read as more
# detector data).
_INFERNO_STOPS = (
    "#000004",
    "#1f0c48",
    "#550f6d",
    "#88226a",
    "#ba3655",
    "#e35933",
    "#f98e09",
    "#f8c932",
    "#fcffa4",
)
_VIRIDIS_STOPS = (
    "#440154",
    "#472d7b",
    "#3b528b",
    "#2c728e",
    "#21918c",
    "#28ae80",
    "#5ec962",
    "#addc30",
    "#fde725",
)
_INTENSITY_LUT = _gradient(_INFERNO_STOPS)
_VALUE_LUT = _gradient(_VIRIDIS_STOPS)
# The same scales as CSS, for their legends.
INTENSITY_GRADIENT_CSS = f"linear-gradient(to right, {', '.join(_INFERNO_STOPS)})"
VALUE_GRADIENT_CSS = f"linear-gradient(to right, {', '.join(_VIRIDIS_STOPS)})"


def load_collection_frames(
    data_dir: Path, collection: dict[str, Any], collections: pl.DataFrame
) -> pl.DataFrame:
    """Every frame in `collection` -- one row of `mpi_collections.parquet`,
    `collections` being all of them -- oldest frame collection first, then by
    frame counter. From step 9's `mpi_frames_cleaned.parquet`, with the
    cleaned pixels; or, until step 9 has run, step 6's `mpi_frames.parquet`,
    without them. Empty if neither has.
    """
    path = data_dir / step_9_pipeline.OUTPUT_FILENAME
    if not path.exists():
        path = data_dir / step_6_pipeline.OUTPUT_FILENAME
    if not path.exists():
        return pl.DataFrame()
    lf = pl.scan_parquet(path)
    frame_collections = (
        lf.group_by("collection_started_at")
        .agg(collection_ended_at=pl.col("collected_at").max())
        .collect()
    )
    starts = step_8_pipeline.frame_collections_in(
        collection, collections, frame_collections
    )
    return (
        lf.filter(
            pl.col("collection_started_at").is_in(
                pl.Series(
                    starts, dtype=frame_collections["collection_started_at"].dtype
                ).implode()
            )
        )
        .sort("collection_started_at", "frame_counter", "collected_at")
        .collect()
    )


@dataclass(frozen=True, slots=True)
class StripColumn:
    """One column of the strip: a frame, a frame missing by its counter, or a
    gap between two frame collections.
    """

    kind: Literal["frame", "missing", "separator"]
    # The frame's row in the frames the strip was rendered from.
    frame_index: int | None = None
    # The frame's counter, or the one the missing frame would have had.
    frame_counter: int | None = None


@dataclass(frozen=True, slots=True)
class BandRange:
    band: Band
    top: int  # In image pixels.
    low: float | None  # None when no frame has a value.
    high: float | None

    def range_text(self) -> str:
        if self.low is None or self.high is None:
            return "no values"
        fmt, unit = self.band.format, f" {self.band.unit}" if self.band.unit else ""
        if self.low == self.high:
            return f"{self.low:{fmt}}{unit} throughout"
        return f"{self.low:{fmt}} to {self.high:{fmt}}{unit}"


@dataclass(frozen=True, slots=True)
class MpiStrip:
    # The image, left to right, as PNGs at most `TILE_WIDTH` wide (when
    # tiled -- see `render_prepared`).
    tiles: tuple[bytes, ...]
    tile_widths: tuple[int, ...]  # In image pixels.
    width: int  # In image pixels: `zoom` per column, or 1 per `bin_columns`.
    height: int
    zoom: int
    # How many columns each image pixel across averages -- more than 1 when
    # the strip's been shrunk to a maximum width.
    bin_columns: int
    columns: list[StripColumn]
    first_pixel_index: int
    pixel_count: int
    bands: list[BandRange]
    # Each frame's pixel values as coloured (per `IntensityMode`), one row
    # per frame, from `first_pixel_index` -- NaN where a frame has none.
    pixel_values: npt.NDArray[np.float64]
    # The values at the ends of the intensity colour scale.
    intensity_low: float
    intensity_high: float

    @property
    def png(self) -> bytes:
        """The whole image -- only when it's in one tile."""
        (png,) = self.tiles
        return png

    @property
    def has_pixel_values(self) -> bool:
        """Whether any frame has a value to colour, in this strip's mode."""
        return bool(np.isfinite(self.pixel_values).any())

    @property
    def detector_height(self) -> int:
        return self.pixel_count * _PIXEL_ROW_HEIGHT

    def column_at(self, image_x: float) -> StripColumn | None:
        i = int(image_x * self.bin_columns // self.zoom)
        return self.columns[i] if 0 <= i < len(self.columns) else None

    def pixel_index_at(self, image_y: float) -> int | None:
        """The detector pixel at `image_y`, if it's in the detector's rows."""
        if not 0 <= image_y < self.detector_height:
            return None
        return self.first_pixel_index + int(image_y // _PIXEL_ROW_HEIGHT)

    def pixel_value(self, frame_index: int, pixel_index: int) -> float | None:
        value = float(
            self.pixel_values[frame_index, pixel_index - self.first_pixel_index]
        )
        return None if np.isnan(value) else value

    def band_at(self, image_y: float) -> BandRange | None:
        """The housekeeping band at `image_y`, if it's in one."""
        return next(
            (b for b in self.bands if b.top <= image_y < b.top + BAND_HEIGHT), None
        )


def _columns(frames: pl.DataFrame) -> list[StripColumn]:
    """`frames` (sorted as `load_collection_frames` returns them) laid out as
    columns: a blank column for every counter skipped within a frame
    collection, and `_SEPARATOR_COLUMNS` between frame collections.
    """
    columns: list[StripColumn] = []
    previous: tuple[datetime, int] | None = None
    for i, (started_at, counter) in enumerate(
        zip(frames["collection_started_at"], frames["frame_counter"], strict=True)
    ):
        if previous is not None and previous[0] != started_at:
            columns += [StripColumn("separator")] * _SEPARATOR_COLUMNS
        elif previous is not None:
            columns += [
                StripColumn("missing", frame_counter=missing)
                for missing in range(previous[1] + 1, counter)
            ]
        columns.append(StripColumn("frame", frame_index=i, frame_counter=counter))
        previous = (started_at, counter)
    return columns


def column_positions(
    columns: list[StripColumn],
    frame_times: Sequence[datetime],
    times: Sequence[datetime],
) -> npt.NDArray[np.float64]:
    """Where each of `times` falls along the strip, in columns from its left
    edge (a frame's column `i` is centred on `i + 0.5`) -- linearly between
    the frames either side, so it lines up with the strip at any zoom. NaN
    outside the first..last frame's time. `frame_times`: each frame's
    `collected_at`, by its `frame_index`.
    """
    xs = [i + 0.5 for i, c in enumerate(columns) if c.frame_index is not None]
    frame_ms = np.array(
        [
            frame_times[c.frame_index].timestamp()
            for c in columns
            if c.frame_index is not None
        ]
    )
    # np.interp needs them ascending; a frame timed out of order mustn't break it.
    frame_ms = np.maximum.accumulate(frame_ms)
    at = np.array([t.timestamp() for t in times], dtype=np.float64)
    if not len(frame_ms):
        return np.full(at.shape, np.nan)
    return np.interp(at, frame_ms, xs, left=np.nan, right=np.nan)


def _scaled(values: npt.NDArray[np.float64], low: float, high: float) -> Any:
    """`values` mapped onto 0..255 (NaN to 0) between `low` and `high` -- the
    middle of the scale when they're equal.
    """
    if high <= low:
        scaled = np.full(values.shape, 128.0)
    else:
        scaled = (values - low) / (high - low) * 255
    return np.nan_to_num(np.clip(scaled, 0, 255)).astype(np.uint8)


def _rgba(
    values: npt.NDArray[np.float64], lut: npt.NDArray[np.uint8], low: float, high: float
) -> npt.NDArray[np.uint8]:
    """`values` coloured through `lut`, transparent grey where they're NaN."""
    rgba = np.empty((*values.shape, 4), dtype=np.uint8)
    rgba[..., :3] = lut[_scaled(values, low, high)]
    rgba[..., 3] = 255
    rgba[np.isnan(values)] = _NO_VALUE_RGBA
    return rgba


def _typical_frames(by_frame: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
    """Which frames (rows of `by_frame`) are typical -- see `IntensityRange`."""
    # Frames with no values at all (e.g. ones cleaning couldn't clean) are
    # left out, rather than making every frame's median NaN.
    has_values = ~np.isnan(by_frame).all(axis=1)
    means = np.full(by_frame.shape[0], np.nan)
    means[has_values] = np.mean(
        by_frame[has_values], axis=1, where=~np.isnan(by_frame[has_values])
    )
    deviations = np.abs(means - np.nanmedian(means))
    return deviations <= _TYPICAL_FRAME_MADS * np.nanmedian(deviations)


def column_count(frames: pl.DataFrame) -> int:
    """How many columns (frames, missing frames and separators) `frames`'
    strip has -- its width at zoom 1.
    """
    return len(_columns(frames)) if not frames.is_empty() else 0


@dataclass(frozen=True, slots=True)
class PreparedFrames:
    """A collection's frames (from `load_collection_frames`), decoded and
    laid out for `render_prepared` -- the slow, per-collection part of
    rendering a strip, done once however many times it's then re-rendered
    (e.g. as the view's settings change).
    """

    columns: list[StripColumn]
    first_pixel_index: int
    pixel_count: int
    # Each frame's raw pixel values, one row per frame, from
    # `first_pixel_index` -- NaN where a frame has none.
    raw_pixels: npt.NDArray[np.float64]
    # Laid out likewise, the pixels after each cleaning step, by its
    # `CLEANED_MODE_COLUMNS` mode -- all NaN when the frames came without
    # them (step 9 hasn't run yet).
    cleaned_pixels: dict[IntensityMode, npt.NDArray[np.float64]]
    # Each of `BANDS`' values per frame -- NaN where a frame has none.
    band_values: tuple[npt.NDArray[np.float64], ...]


def _aligned_pixels(
    frames: pl.DataFrame,
    column: str,
    first_pixel: int,
    shape: tuple[int, ...],
) -> npt.NDArray[np.float64]:
    """`frames[column]`'s pixels laid out like `PreparedFrames.raw_pixels`
    (`shape`, from `first_pixel`) -- all NaN if `frames` hasn't the column.
    """
    out = np.full(shape, np.nan)
    if column not in frames.columns:
        return out
    first, values = step_9_pipeline.pixel_matrix(frames, column)
    offset = first - first_pixel
    width = min(values.shape[1], shape[1] - offset)
    out[:, offset : offset + width] = values[:, :width]
    return out


def prepare_frames(frames: pl.DataFrame) -> PreparedFrames | None:
    """`frames` (from `load_collection_frames`) ready to render -- see
    `PreparedFrames`. None when there are no frames.
    """
    if frames.is_empty():
        return None
    first_pixel, raw_pixels = step_9_pipeline.pixel_matrix(frames)
    return PreparedFrames(
        columns=_columns(frames),
        first_pixel_index=first_pixel,
        pixel_count=raw_pixels.shape[1],
        raw_pixels=raw_pixels,
        cleaned_pixels={
            mode: _aligned_pixels(frames, column, first_pixel, raw_pixels.shape)
            for mode, column in CLEANED_MODE_COLUMNS.items()
        },
        band_values=tuple(
            frames[band.column].cast(pl.Float64).fill_null(np.nan).to_numpy()
            if band.column in frames.columns
            else np.full(frames.height, np.nan)
            for band in BANDS
        ),
    )


def render_strip(
    frames: pl.DataFrame,
    *,
    zoom: int = 1,
    mode: IntensityMode = "raw",
    intensity_range: IntensityRange = "typical",
) -> MpiStrip | None:
    """`frames` (from `load_collection_frames`) as a strip image -- see
    `render_prepared`. None when there are no frames.
    """
    prepared = prepare_frames(frames)
    if prepared is None:
        return None
    return render_prepared(
        prepared, zoom=zoom, mode=mode, intensity_range=intensity_range
    )


def thumbnails(
    data_dir: Path,
    collections: pl.DataFrame,
    width: int,
    modes: tuple[IntensityMode, ...] = ("raw",),
) -> list[tuple[bytes | None, ...]]:
    """Each of `collections`' (`mpi_collections.parquet`'s rows, in order)
    frames as a detector-only strip PNG at most `width` wide, one per `modes`
    -- None for one with no frames downlinked. From the same file as
    `load_collection_frames`, read once for them all.
    """
    path = data_dir / step_9_pipeline.OUTPUT_FILENAME
    if not path.exists():
        path = data_dir / step_6_pipeline.OUTPUT_FILENAME
    if not path.exists() or collections.is_empty():
        return [(None,) * len(modes)] * collections.height
    # Just the cleaned columns `modes` show: decoding each one's JSON for
    # every frame is most of the time.
    shown = {
        CLEANED_MODE_COLUMNS.get(mode, step_9_pipeline.LEVELS_RESTORED_COLUMN)
        for mode in modes
        if mode != "raw"
    }
    frames = (
        pl.scan_parquet(path)
        .drop(set(CLEANED_MODE_COLUMNS.values()) - shown, strict=False)
        .collect()
    )
    frame_collections = frames.group_by("collection_started_at").agg(
        collection_ended_at=pl.col("collected_at").max()
    )
    out: list[tuple[bytes | None, ...]] = []
    for row in collections.iter_rows(named=True):
        starts = step_8_pipeline.frame_collections_in(
            row, collections, frame_collections
        )
        prepared = prepare_frames(
            frames.filter(
                pl.col("collection_started_at").is_in(
                    pl.Series(
                        starts, dtype=frame_collections["collection_started_at"].dtype
                    ).implode()
                )
            ).sort("collection_started_at", "frame_counter", "collected_at")
        )
        out.append(
            tuple(
                None
                if prepared is None
                else render_prepared(
                    prepared, mode=mode, max_width=width, detector_only=True
                ).png
                for mode in modes
            )
        )
    return out


def _shrunk(image: npt.NDArray[np.uint8], bin_columns: int) -> npt.NDArray[np.uint8]:
    """`image` with each run of `bin_columns` columns (the last maybe fewer)
    averaged into one -- as a browser does, scaling an image down smoothly.
    Colour's averaged weighted by opacity, so a frame next to a transparent
    gap keeps its colour, just fainter.
    """
    width = int(image.shape[1])
    starts = np.arange(0, width, bin_columns, dtype=np.intp)
    counts = np.diff(np.append(starts, width)).astype(np.float64)
    rgba = image.astype(np.float64)
    alpha = rgba[..., 3:]
    alpha_sum = np.add.reduceat(alpha, starts, axis=1)
    rgb = np.add.reduceat(rgba[..., :3] * alpha, starts, axis=1) / np.maximum(
        alpha_sum, 1
    )
    out = np.concatenate([rgb, alpha_sum / counts[None, :, None]], axis=2)
    return out.round().astype(np.uint8)


def _png(image: npt.NDArray[np.uint8]) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image), "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _mode_values(
    prepared: PreparedFrames, mode: IntensityMode
) -> npt.NDArray[np.float64]:
    """Each frame's pixel values as `mode` colours them."""
    if mode == "raw":
        return prepared.raw_pixels
    if mode in CLEANED_MODE_COLUMNS:
        return prepared.cleaned_pixels[mode]
    # "levels_restored_minus_median".
    by_frame = prepared.cleaned_pixels["levels_restored"]
    if np.isnan(by_frame).all():  # nanmedian warns on all-NaN.
        return by_frame
    return by_frame - np.nanmedian(by_frame, axis=0)


def render_prepared(  # noqa: PLR0913
    prepared: PreparedFrames,
    *,
    zoom: int = 1,
    mode: IntensityMode = "raw",
    intensity_range: IntensityRange = "typical",
    max_width: int | None = None,
    tile_width: int | None = None,
    detector_only: bool = False,
) -> MpiStrip:
    """`prepared`'s frames as a strip image, `zoom` image pixels across per
    frame (less, if that would make it too wide to show) -- or, when that's
    wider than `max_width`, shrunk to it (or just under), each image pixel
    across averaging the colours of `bin_columns` columns. Split into tiles
    at most `tile_width` wide, if given; one image if not. `detector_only`:
    just the detector, one image row per pixel, without the bands -- e.g.
    for a thumbnail.
    """
    columns = prepared.columns
    zoom = max(1, min(zoom, _MAX_WIDTH // len(columns)))
    frame_columns = np.array(
        [c.frame_index if c.kind == "frame" else -1 for c in columns]
    )
    is_frame = frame_columns >= 0
    rows = frame_columns[is_frame]

    first_pixel, pixel_count = prepared.first_pixel_index, prepared.pixel_count
    by_frame = _mode_values(prepared, mode)
    if np.isnan(by_frame).all():
        low = high = 0.0  # Nothing to show, e.g. no frame could be cleaned.
    elif intensity_range == "typical":
        typical = by_frame[_typical_frames(by_frame)]
        low, high = (float(v) for v in np.nanpercentile(typical, _PERCENTILE_RANGE))
    else:
        low, high = float(np.nanmin(by_frame)), float(np.nanmax(by_frame))

    row_height = 1 if detector_only else _PIXEL_ROW_HEIGHT
    detector_height = pixel_count * row_height
    bands_top = detector_height + _DETECTOR_GAP
    height = (
        detector_height
        if detector_only
        else bands_top + len(BANDS) * (BAND_HEIGHT + _BAND_GAP) - _BAND_GAP
    )
    image = np.zeros((height, len(columns), 4), dtype=np.uint8)  # Transparent.
    image[:, np.array([c.kind == "missing" for c in columns])] = _MISSING_RGBA

    detector = _rgba(by_frame[rows].T, _INTENSITY_LUT, low, high)
    image[:detector_height, is_frame] = np.repeat(detector, row_height, axis=0)

    band_ranges: list[BandRange] = []
    for i, (band, values) in enumerate(
        zip(() if detector_only else BANDS, prepared.band_values, strict=False)
    ):
        top = bands_top + i * (BAND_HEIGHT + _BAND_GAP)
        has_values = not np.isnan(values).all()
        band_low = float(np.nanmin(values)) if has_values else None
        band_high = float(np.nanmax(values)) if has_values else None
        colours = _rgba(values[rows], _VALUE_LUT, band_low or 0.0, band_high or 0.0)
        image[top : top + BAND_HEIGHT, is_frame] = colours
        band_ranges.append(BandRange(band, top, band_low, band_high))

    bin_columns = 1
    if max_width is not None and len(columns) > max_width:
        zoom = 1
        bin_columns = math.ceil(len(columns) / max_width)
        image = _shrunk(image, bin_columns)
    elif zoom > 1:
        image = np.repeat(image, zoom, axis=1)
    width = image.shape[1]
    step = tile_width or width
    tiles = tuple(
        _png(image[:, start : start + step]) for start in range(0, width, step)
    )
    return MpiStrip(
        tiles=tiles,
        tile_widths=tuple(min(step, width - start) for start in range(0, width, step)),
        width=width,
        height=height,
        zoom=zoom,
        bin_columns=bin_columns,
        columns=columns,
        first_pixel_index=first_pixel,
        pixel_count=pixel_count,
        bands=band_ranges,
        pixel_values=by_frame,
        intensity_low=low,
        intensity_high=high,
    )
