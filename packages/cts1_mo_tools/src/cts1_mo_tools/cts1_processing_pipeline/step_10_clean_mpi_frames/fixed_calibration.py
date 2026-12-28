"""Step 10's fixed calibration cleaning: `night_reference`'s, against a
background stored in `fixed_calibration.json` instead of one fitted on
every run, so a recording is cleaned from its own frames alone -- whatever
else is (or isn't) in the input, and without changing as more is
downlinked.

The background is an instrument constant: the night reference's fit on
each of its dark recordings alone matches the pooled fit to 1-17 DN RMS
from 2026-08 to 2026-11, against a ~5000 DN pattern, so it's stored once.
With the same recordings in the input, this gives the night reference's
output exactly. The same limits apply: pixels 48-112, integration periods
260 and 1000, and board temperatures outside those it was measured at are
an extrapolation.

To refit it (e.g. once more dark recordings are downlinked, or if
`night_reference.DARK_WINDOWS` changes), with `mpi_frames.parquet` in the data
directory, run this module (the command's in the pipeline README):

    uv run python -m <this module's dotted path> [DATA_DIR]

Pure numpy, but for that refit: see `pipeline.py` for reading and writing
the frames.
"""

# The cleaning itself is the night reference's, which owns it.
# pyright: reportPrivateUsage=false

from __future__ import annotations

__all__ = [
    "CALIBRATION_PATH",
    "backgrounds_from",
    "clean_with_fixed_calibration",
    "fit_calibration",
]

import json
import sys
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cts1_mo_tools.cts1_processing_pipeline.step_9_extract_mpi_frames import (
    pipeline as step_9_pipeline,
)

from .night_reference import (
    ReferenceFrames,
    _Background,
    _dark_frames,
    _fit_backgrounds,
    _raw_counts,
    _recordings,
    _subtract_background,
)

if TYPE_CHECKING:
    import numpy.typing as npt

CALIBRATION_PATH = Path(__file__).with_name("fixed_calibration.json")


def backgrounds_from(calibration: dict[str, Any]) -> dict[int, _Background]:
    """The backgrounds in `calibration` (as `fit_calibration` returns)."""
    return {
        int(period): _Background(
            pattern=np.array(bg["pattern"], dtype=np.float64),
            per_count=np.array(bg["per_count"], dtype=np.float64),
            temperature=float(bg["temperature"]),
            level_per_frame=float(bg["level_per_frame"]),
        )
        for period, bg in calibration["backgrounds"].items()
    }


@cache
def _stored_backgrounds() -> dict[int, _Background]:
    """`fixed_calibration.json`'s -- read on first use, so a refit can run
    without one.
    """
    return backgrounds_from(json.loads(CALIBRATION_PATH.read_text()))


def clean_with_fixed_calibration(
    frames: ReferenceFrames, backgrounds: dict[int, _Background] | None = None
) -> npt.NDArray[np.float64]:
    """`frames`' pixels cleaned as `night_reference.clean_with_night_reference`
    does, but against `backgrounds` (the stored calibration by default) --
    NaN for a frame of an integration period it has none for, in a
    recording with no estimate, or in a range that can't be put back.
    """
    backgrounds = _stored_backgrounds() if backgrounds is None else backgrounds
    cleaned = np.full_like(frames.pixels, np.nan)
    for rec in _recordings(frames):
        counts, ok = _raw_counts(rec, own_estimate_only=False)
        cleaned[rec.rows] = _subtract_background(rec, counts, ok, backgrounds)
    return cleaned


def fit_calibration(frames: ReferenceFrames) -> dict[str, Any]:
    """The night reference's backgrounds, fitted on `frames` as it does every
    run, as stored in `fixed_calibration.json`.
    """
    backgrounds = _fit_backgrounds(frames, _recordings(frames))
    dark = _dark_frames(frames)
    return {
        "fitted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dark_frames_by_period": {
            str(p): int((dark & (frames.integration_period == p)).sum())
            for p in sorted(backgrounds)
        },
        "units": "pattern: DN, less its own mean; per_count: DN per count of "
        "board temperature (128 counts per degree C) about `temperature` "
        "(counts); level_per_frame: DN per frame counter step",
        "backgrounds": {
            str(period): {
                "temperature": round(bg.temperature, 3),
                "level_per_frame": round(bg.level_per_frame, 6),
                "pattern": np.round(bg.pattern, 2).tolist(),
                "per_count": np.round(bg.per_count, 6).tolist(),
            }
            for period, bg in sorted(backgrounds.items())
        },
    }


def _refit(data_dir: Path | None) -> None:
    import polars as pl  # noqa: PLC0415 -- only for this refit.

    from . import pipeline  # noqa: PLC0415 -- it imports this module.

    data_dir = pipeline.DEFAULT_DATA_DIR if data_dir is None else data_dir
    path = data_dir / step_9_pipeline.OUTPUT_FILENAME
    frames = pl.read_parquet(path).sort(*pipeline.SORT_COLUMNS)
    first_pixel, pixels = pipeline.pixel_matrix(frames)
    recording = (
        frames["collection_started_at"].rank("dense").to_numpy().astype(np.int64)
    )
    *_, reference = pipeline.reference_frames(frames, pixels, first_pixel, recording)
    if reference is None:
        sys.exit(f"No frames on the night reference's pixels in {path}.")
    calibration = fit_calibration(reference)
    if not calibration["backgrounds"]:
        sys.exit(f"No dark frames in {path}: the calibration is left as it was.")
    CALIBRATION_PATH.write_text(json.dumps(calibration, indent=1) + "\n")
    print(f"Wrote {CALIBRATION_PATH}: {calibration['dark_frames_by_period']}")  # noqa: T201


if __name__ == "__main__":
    _refit(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
