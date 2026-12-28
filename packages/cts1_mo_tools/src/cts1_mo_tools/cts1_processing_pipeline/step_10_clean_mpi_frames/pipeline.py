"""Step 10: clean MPI frames' pixels, as simple_sat_ops' MPI viewer does.

Reads step 9's `mpi_frames.parquet` and writes `mpi_frames_cleaned.parquet`:
the same rows and columns, plus the frame's pixels after each of the
cleaning steps (see `cleaning.py` for what each does), as JSON arrays like
`pixels` and on the same pixel indices:

* `pixels_clean_step_1`: the instrument's own background subtraction
  undone -- raw counts. Null before a recording's first background estimate.
* `pixels_clean_step_2`: ...and detrended across the frame's strip.
* `pixels_clean_step_3`: ...and a local, sliding background subtracted --
  fully cleaned.
* `pixels_clean_night_reference`: the other cleaning (`night_reference.py`),
  against a background measured in the dark in place of steps 2 and 3. Null
  for a pixel range or integration period with no such background.
* `pixels_clean_fixed_calibration`: the night reference's cleaning against
  a stored background (`fixed_calibration.py`) rather than one fitted each
  run, so each recording is cleaned from its own frames alone. Null where
  the night reference's would be for want of pixels or period.
* `pixels_raw_levels_restored`: raw counts with only the instrument's re-zeroing
  taken out (`levels_restored.py`), no background subtracted. Null for a recording
  with no background estimate.

And three numbers per frame, the pixel index of the "moment" of its signal
(the centroid of its cleaned values above their baseline, negatives counted
as none) -- null for a frame with no values or no signal above it:

* `moment_levels_restored_minus_median`: of `pixels_raw_levels_restored`
  less each pixel's median over the frame's recording (baseline 0).
* `moment_night_reference`: of `pixels_clean_night_reference` (baseline the
  pedestal, 2000 DN).
* `moment_fixed_calibration`: of `pixels_clean_fixed_calibration` (likewise).

With each, its signal strength (`signal_strength_levels_restored_minus_median`,
`signal_strength_night_reference`, `signal_strength_fixed_calibration`): the
total, DN, above the baseline the moment is weighted by -- 0 for a frame with
none, so whose moment is null; null for a frame with no values. A weak
frame's moment is mostly noise, centring on mid-strip: filter on this.

Each pixel column is null for a frame that has no value at that step. A frame's cleaned
values depend on its neighbours (back to its range's background estimate, up
to 256 frames before it, and the sweeps either side), so they can change as
more of a recording is downlinked: the whole file is recomputed every run,
like step 9's. The night reference's also change if more of the recordings
it's measured on is downlinked; the fixed calibration's don't.

Each frame collection (`collection_started_at`, from step 9) is cleaned on
its own, as the frame counter restarts with every recording.
"""

from __future__ import annotations

__all__ = [
    "CLEANED_PIXEL_COLUMNS",
    "DEFAULT_DATA_DIR",
    "FIXED_CALIBRATION_COLUMN",
    "LEVELS_RESTORED_COLUMN",
    "MOMENT_COLUMNS",
    "NIGHT_REFERENCE_COLUMN",
    "OUTPUT_FILENAME",
    "SORT_COLUMNS",
    "STRENGTH_COLUMNS",
    "add_cleaned_pixels",
    "pixel_matrix",
    "reference_frames",
    "run",
    "signal_moment",
    "signal_strength",
]

import warnings
from typing import TYPE_CHECKING

import numpy as np
import orjson
import polars as pl
from loguru import logger

from cts1_mo_tools.cts1_processing_pipeline.step_9_extract_mpi_frames import (
    pipeline as step_9_pipeline,
)
from cts1_mo_tools.plural import plural

from . import cleaning, fixed_calibration, levels_restored, night_reference

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import numpy.typing as npt

DEFAULT_DATA_DIR = step_9_pipeline.DEFAULT_DATA_DIR
OUTPUT_FILENAME = "mpi_frames_cleaned.parquet"

# The pixel columns this step adds, one per cleaning step, in order.
CLEANED_PIXEL_COLUMNS = (
    "pixels_clean_step_1",
    "pixels_clean_step_2",
    "pixels_clean_step_3",
)
# The column the night reference cleaning adds: an alternative to steps 2
# and 3, so not one of the steps above.
NIGHT_REFERENCE_COLUMN = "pixels_clean_night_reference"
# The column the fixed calibration cleaning adds: the night reference's, but
# against a stored background, so no other recording is needed.
FIXED_CALIBRATION_COLUMN = "pixels_clean_fixed_calibration"
# The column of raw counts with the instrument's re-zeroing undone.
LEVELS_RESTORED_COLUMN = "pixels_raw_levels_restored"
# The signal moment columns, by the pixel column they're the moment of.
MOMENT_COLUMNS = {
    LEVELS_RESTORED_COLUMN: "moment_levels_restored_minus_median",
    NIGHT_REFERENCE_COLUMN: "moment_night_reference",
    FIXED_CALIBRATION_COLUMN: "moment_fixed_calibration",
}
# Their signal strength columns, likewise.
STRENGTH_COLUMNS = {
    LEVELS_RESTORED_COLUMN: "signal_strength_levels_restored_minus_median",
    NIGHT_REFERENCE_COLUMN: "signal_strength_night_reference",
    FIXED_CALIBRATION_COLUMN: "signal_strength_fixed_calibration",
}
_MOMENT_DECIMALS = 2
# Cleaned values are written to this many decimal places (raw ones are whole
# DN, so this is well under their precision).
_DECIMALS = 1
# The order frames are cleaned in: by recording, then frame counter.
SORT_COLUMNS = ("collection_started_at", "frame_counter", "collected_at")


def _pixel_lists(frames: pl.DataFrame, column: str) -> pl.Series:
    """`frames[column]` (JSON arrays of pixel values) decoded, a frame with
    none (null) as an empty list -- so each frame's values in the exploded
    series are exactly its list's length.
    """
    return (
        frames[column]
        .str.json_decode(pl.List(pl.Float64))
        .fill_null(pl.Series([[]], dtype=pl.List(pl.Float64)))
    )


def pixel_matrix(
    frames: pl.DataFrame, column: str = "pixels"
) -> tuple[int, npt.NDArray[np.float64]]:
    """`frames[column]` (JSON arrays of pixel values, each starting at its
    frame's `first_pixel_index`) as one row per frame, from the lowest pixel
    index any frame starts at -- NaN where a frame has no value. Vectorised,
    rather than a Python loop over frames, as a long collection has
    thousands.
    """
    pixels = _pixel_lists(frames, column)
    lengths = pixels.list.len().to_numpy().astype(np.int64)
    firsts = frames["first_pixel_index"].to_numpy().astype(np.int64)
    first_pixel = int(firsts.min())
    pixel_count = max(1, int((firsts + lengths).max()) - first_pixel)
    matrix = np.full((frames.height, pixel_count), np.nan)
    values = (pixels.explode(empty_as_null=False).fill_null(np.nan).to_numpy()).astype(
        np.float64
    )
    if len(values):
        rows = np.repeat(np.arange(frames.height), lengths)
        # Each value's position within its own frame's list.
        offsets = np.arange(len(values)) - np.repeat(
            np.cumsum(lengths) - lengths, lengths
        )
        matrix[rows, np.repeat(firsts - first_pixel, lengths) + offsets] = values
    return first_pixel, matrix


def _to_json(
    matrix: npt.NDArray[np.float64], frames: pl.DataFrame, first_pixel: int
) -> list[str | None]:
    """Each row of `matrix` (laid out as `pixel_matrix` returns) as a JSON
    array over that frame's own pixels (as in its `pixels`) -- null for a
    frame without a value, and within the array for a pixel without one.
    """
    lengths = _pixel_lists(frames, "pixels").list.len().to_list()
    starts = (frames["first_pixel_index"] - first_pixel).to_list()
    rounded = np.round(matrix, _DECIMALS)
    out: list[str | None] = []
    for row, start, length in zip(rounded, starts, lengths, strict=True):
        values = row[start : start + length]
        if not length or np.isnan(values).all():
            out.append(None)
        elif np.array_equal(values, np.trunc(values)):
            # Whole DN (as step 1's usually are): written as integers, which
            # is about a third smaller.
            out.append(orjson.dumps(values.astype(np.int64).tolist()).decode())
        else:
            # orjson writes NaN as null.
            out.append(orjson.dumps(values.tolist()).decode())
    return out


def signal_strength(
    values: npt.NDArray[np.float64], baseline: float
) -> npt.NDArray[np.float64]:
    """Each row of `values`' total above `baseline` (below it counted as
    nothing, as for `signal_moment`) -- 0 for a row with none.
    """
    return np.clip(np.nan_to_num(values - baseline), 0, None).sum(axis=1)


def signal_moment(
    values: npt.NDArray[np.float64], first_pixel: int, baseline: float
) -> npt.NDArray[np.float64]:
    """Each row of `values` (laid out as `pixel_matrix` returns, from
    `first_pixel`)'s moment: the pixel index its values above `baseline`
    centre on, below it counted as nothing -- NaN for a row with none above.
    """
    signal = np.clip(np.nan_to_num(values - baseline), 0, None)
    total = signal_strength(values, baseline)
    index = first_pixel + np.arange(values.shape[1], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, signal @ index / total, np.nan)


def _minus_recording_median(
    values: npt.NDArray[np.float64], recording: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """`values` less each pixel's median over its recording's frames -- as
    the MPI Vis page's "minus each pixel's median", per recording.
    """
    out = values.copy()
    starts = np.flatnonzero(np.diff(recording, prepend=recording[:1] - 1)).tolist()
    for start, end in zip(starts, [*starts[1:], len(recording)], strict=True):
        with warnings.catch_warnings():  # All-NaN pixels stay NaN.
            warnings.simplefilter("ignore", RuntimeWarning)
            out[start:end] -= np.nanmedian(values[start:end], axis=0)
    return out


def reference_frames(
    frames: pl.DataFrame,
    pixels: npt.NDArray[np.float64],
    first_pixel: int,
    recording: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.bool_], slice, night_reference.ReferenceFrames | None]:
    """The frames on exactly the pixels the night reference covers (which,
    where in `pixels` its pixels are, and those frames as it reads them --
    None if there are none). `frames` sorted, and `pixels`, `first_pixel`
    and `recording` laid out, as `add_cleaned_pixels` does.
    """
    covered = (
        (frames["first_pixel_index"] == night_reference.FIRST_PIXEL)
        & (_pixel_lists(frames, "pixels").list.len() == night_reference.PIXEL_COUNT)
        & frames["board_temperature_c"].is_not_null()
        & frames["integration_period"].is_not_null()
    ).to_numpy()
    start = night_reference.FIRST_PIXEL - first_pixel
    strip = slice(start, start + night_reference.PIXEL_COUNT)
    if not covered.any():
        return covered, strip, None
    used = frames.filter(covered)
    return (
        covered,
        strip,
        night_reference.ReferenceFrames(
            pixels=pixels[covered, strip],
            counter=used["frame_counter"].to_numpy().astype(np.int64),
            target_voltage=(
                used["inner_dome_voltage_setting"].fill_null(-1).to_numpy()
            ).astype(np.int64),
            recording=recording[covered],
            collected_at_us=used["collected_at"].dt.timestamp("us").to_numpy(),
            temperature=(
                used["board_temperature_c"].to_numpy()
                * step_9_pipeline.BOARD_TEMPERATURE_COUNTS_PER_C
            ),
            integration_period=used["integration_period"].to_numpy().astype(np.int64),
        ),
    )


def _cleaned_on_reference_pixels(
    frames: pl.DataFrame,
    pixels: npt.NDArray[np.float64],
    first_pixel: int,
    recording: npt.NDArray[np.int64],
    clean: Callable[[night_reference.ReferenceFrames], npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """`pixels` cleaned by `clean` (the night reference's, or the fixed
    calibration's), laid out likewise -- NaN for frames not on exactly the
    pixels it covers.
    """
    out = np.full_like(pixels, np.nan)
    covered, strip, reference = reference_frames(frames, pixels, first_pixel, recording)
    if reference is not None:
        out[covered, strip] = clean(reference)
    return out


def add_cleaned_pixels(frames: pl.DataFrame) -> pl.DataFrame:
    """`frames` (`mpi_frames.parquet`'s rows) sorted by recording then frame
    counter, with `CLEANED_PIXEL_COLUMNS`, `NIGHT_REFERENCE_COLUMN` and
    `FIXED_CALIBRATION_COLUMN`, `LEVELS_RESTORED_COLUMN` and
    `MOMENT_COLUMNS` and `STRENGTH_COLUMNS` added --
    see the module docstring.
    """
    frames = frames.sort(*SORT_COLUMNS)
    if frames.is_empty():
        return frames.with_columns(
            *(
                pl.lit(None, dtype=pl.String).alias(c)
                for c in (
                    *CLEANED_PIXEL_COLUMNS,
                    NIGHT_REFERENCE_COLUMN,
                    FIXED_CALIBRATION_COLUMN,
                    LEVELS_RESTORED_COLUMN,
                )
            ),
            *(
                pl.lit(None, dtype=pl.Float64).alias(c)
                for c in (*MOMENT_COLUMNS.values(), *STRENGTH_COLUMNS.values())
            ),
        )
    first_pixel, pixels = pixel_matrix(frames)
    recording = (
        frames["collection_started_at"].rank("dense").to_numpy().astype(np.int64)
    )
    counter = frames["frame_counter"].to_numpy().astype(np.int64)
    target_voltage = (
        frames["inner_dome_voltage_setting"].fill_null(-1).to_numpy()
    ).astype(np.int64)
    cleaned = cleaning.clean_pixels(
        pixels, counter=counter, target_voltage=target_voltage, recording=recording
    )
    on_reference_pixels = (frames, pixels, first_pixel, recording)
    by_night_reference = _cleaned_on_reference_pixels(
        *on_reference_pixels, night_reference.clean_with_night_reference
    )
    by_fixed_calibration = _cleaned_on_reference_pixels(
        *on_reference_pixels, fixed_calibration.clean_with_fixed_calibration
    )
    by_restoring_levels = levels_restored.restore_levels(
        pixels, counter, target_voltage, recording
    )
    # Each moment's values and baseline, by its pixel column.
    signals = {
        LEVELS_RESTORED_COLUMN: (
            _minus_recording_median(by_restoring_levels, recording),
            0.0,
        ),
        NIGHT_REFERENCE_COLUMN: (by_night_reference, cleaning.PEDESTAL),
        FIXED_CALIBRATION_COLUMN: (by_fixed_calibration, cleaning.PEDESTAL),
    }
    return frames.with_columns(
        *(
            pl.Series(name, _to_json(values, frames, first_pixel), dtype=pl.String)
            for name, values in zip(
                (
                    *CLEANED_PIXEL_COLUMNS,
                    NIGHT_REFERENCE_COLUMN,
                    FIXED_CALIBRATION_COLUMN,
                    LEVELS_RESTORED_COLUMN,
                ),
                (
                    cleaned.step_1,
                    cleaned.step_2,
                    cleaned.step_3,
                    by_night_reference,
                    by_fixed_calibration,
                    by_restoring_levels,
                ),
                strict=True,
            )
        ),
        *(
            pl.Series(
                MOMENT_COLUMNS[column],
                np.round(
                    signal_moment(values, first_pixel, baseline), _MOMENT_DECIMALS
                ),
            ).fill_nan(None)
            for column, (values, baseline) in signals.items()
        ),
        *(
            pl.Series(
                STRENGTH_COLUMNS[column],
                np.where(
                    np.isnan(values).all(axis=1),
                    np.nan,
                    np.round(signal_strength(values, baseline), _DECIMALS),
                ),
            ).fill_nan(None)
            for column, (values, baseline) in signals.items()
        ),
    )


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    """Write `df` to `path` via a temp file + rename, so a crash mid-write
    can't leave a truncated/corrupt parquet file at `path`.
    """
    tmp_path = path.with_suffix(".tmp")
    df.write_parquet(tmp_path)
    tmp_path.replace(path)


def run(*, data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Recompute `mpi_frames_cleaned.parquet` from step 9's output.

    Reads `mpi_frames.parquet` from `data_dir` (where step 9 writes it) and
    writes the result back into the same directory -- parquet-in-parquet-out,
    no database involved.
    """
    frames_path = data_dir / step_9_pipeline.OUTPUT_FILENAME
    if not frames_path.exists():
        msg = f"{frames_path} not found -- run step_9 first."
        raise FileNotFoundError(msg)
    logger.info(f"Reading {frames_path}")
    result = add_cleaned_pixels(pl.read_parquet(frames_path))

    out_path = data_dir / OUTPUT_FILENAME
    _write_parquet_atomic(result, out_path)
    counts = ", ".join(
        f"step {i}: {result[c].is_not_null().sum():,}"
        for i, c in enumerate(CLEANED_PIXEL_COLUMNS, start=1)
    )
    logger.info(
        f"Done. {plural(result.height, 'MPI frame')} written to {out_path}, with "
        f"cleaned pixels for {counts}, night reference: "
        f"{result[NIGHT_REFERENCE_COLUMN].is_not_null().sum():,}, fixed "
        f"calibration: {result[FIXED_CALIBRATION_COLUMN].is_not_null().sum():,}, "
        f"raw levels restored: {result[LEVELS_RESTORED_COLUMN].is_not_null().sum():,}."
    )
