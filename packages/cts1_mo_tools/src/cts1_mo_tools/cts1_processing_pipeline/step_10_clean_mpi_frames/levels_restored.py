"""Step 10's raw counts, levels restored: the frames as the detector measured them,
with the instrument's re-zeroing taken out, and nothing else.

Every 256 frames the MPI keeps a frame as its new background estimate and
subtracts it from every frame after it, so the strip snaps back to ~2000 DN
each time (e.g. 2026-11-14's recording at frame 450, after drifting ~200 DN
up). This undoes that, using `night_reference`'s first and last steps
without its dark background in between:

1. Undo the instrument's subtraction, per pixel: add each range's estimate
   back on (a range whose estimate never came down gets it back by matching
   the frames either side of where it fell). Raw counts, ~21000 DN.
2. Match each range's whole-strip level to the one before it. The estimate
   frames read a nearly uniform 80-200 DN off their neighbours, so step 1
   alone still steps at every one; the per-pixel shape it gets right.

No background is taken off and nothing outside the recording is used: the
result is on the scale of the recording's first range's raw counts, noise,
fixed pattern, temperature drift and ion signal all left in. A range that
can't be matched (no frames on one side of its estimate) keeps step 1's level.

Pure numpy: see `pipeline.py` for reading and writing the frames.
"""

# The re-zero handling is shared with `night_reference`, which owns it.
# pyright: reportPrivateUsage=false

from __future__ import annotations

__all__ = ["restore_levels"]

from typing import TYPE_CHECKING

import numpy as np

from .night_reference import ReferenceFrames, _match_levels, _raw_counts, _recordings

if TYPE_CHECKING:
    import numpy.typing as npt


def restore_levels(
    pixels: npt.NDArray[np.float64],
    counter: npt.NDArray[np.int64],
    target_voltage: npt.NDArray[np.int64],
    recording: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """`pixels` (one row per frame, sorted by `recording` then `counter`, as
    for `cleaning.clean_pixels`) with levels restored as in the module docstring -- NaN
    for a frame in a recording with no estimate, or one that can't be put
    back, and for pixels a recording doesn't have.
    """
    out = np.full_like(pixels, np.nan)
    starts = np.flatnonzero(np.diff(recording, prepend=recording[:1] - 1)).tolist()
    for start, end in zip(starts, [*starts[1:], len(recording)], strict=True):
        # Only the pixels this recording has (all its frames share a range).
        cols = np.flatnonzero(~np.isnan(pixels[start:end]).all(axis=0))
        n = end - start
        unused = np.zeros(n)
        recs = _recordings(
            ReferenceFrames(
                pixels=pixels[start:end][:, cols],
                counter=counter[start:end],
                target_voltage=target_voltage[start:end],
                recording=np.zeros(n, dtype=np.int64),
                collected_at_us=unused.astype(np.int64),
                temperature=unused,
                integration_period=unused.astype(np.int64),
            )
        )
        for rec in recs:  # One, or none if it has no estimate.
            counts, ok = _raw_counts(rec, own_estimate_only=False)
            counts[~ok] = np.nan
            out[start:end, cols] = _match_levels(rec, counts)
    return out
