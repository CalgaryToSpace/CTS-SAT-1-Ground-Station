import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from cts1_mo_tools.cts1_processing_pipeline.step_9_extract_mpi_frames import (
    pipeline as step_9_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_10_clean_mpi_frames import (
    cleaning,
    fixed_calibration,
    levels_restored,
)
from cts1_mo_tools.cts1_processing_pipeline.step_10_clean_mpi_frames import (
    pipeline as step_10_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui import mpi_strip

_FPI = 16
_NPIX = 65
# The instrument keeps a background estimate every 256 frames (16 sweeps).
_KEY_EVERY = 256
_T0 = datetime(2026, 10, 20, 19, 21, tzinfo=UTC)


def _setpoint(row: int) -> int:
    return (row + 1) * (65536 // _FPI) - 1


def _target_voltages(n: int, first_counter: int = 0) -> np.ndarray:
    """Each frame's inner dome target voltage for a recording of back-to-back
    16-step sweeps -- frame k's aux carries the setpoint frame k+1's column
    comes from (see `cleaning._sweep_columns`).
    """

    def row_for_column(col: int) -> int:
        return _FPI - 1 if col in (0, _FPI - 1) else _FPI - 2 - col

    return np.array(
        [_setpoint(row_for_column((first_counter + k + 1) % _FPI)) for k in range(n)]
    )


def _recording(
    n: int, bump_frame: int, *, first_counter: int = 0, bump: float = 500.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frames as the instrument sends them, counters from `first_counter`: a
    drifting, tilted background with a `bump` of ion signal on pixels 30-34
    of `bump_frame`, every frame sent as `raw - background(last estimate) +
    2000` except the estimate frames (counter a multiple of 256), sent raw.
    """
    counter = np.arange(first_counter, first_counter + n)
    t = counter.astype(float)[:, None]
    j = np.arange(_NPIX, dtype=float)[None, :]
    raw = 18_000 + 0.5 * t + 3.0 * j + np.zeros((n, _NPIX))
    raw[bump_frame, 30:35] += bump
    sent = raw.copy()
    for k, ctr in enumerate(counter.tolist()):
        key = ctr - ctr % _KEY_EVERY - first_counter
        if key >= 0 and k != key:
            sent[k] = raw[k] - raw[key] + cleaning.PEDESTAL
        elif key < 0:
            # Before the first estimate in the recording: against one we
            # never received.
            sent[k] = raw[k] - 17_000 + cleaning.PEDESTAL
    return sent, counter, _target_voltages(n, first_counter)


def test_cleaning_flattens_background_and_keeps_signal() -> None:
    n, bump_frame = 4 * _KEY_EVERY, 600
    sent, counter, tv = _recording(n, bump_frame)
    cleaned = cleaning.clean_pixels(sent, counter, tv, np.zeros(n, dtype=int))

    # Step 1 is raw counts: the stripes are gone, but not the drift. Frame 0
    # has no frame before it to place it in its sweep, so isn't taken as the
    # first estimate (as in simple_sat_ops): step 1 starts at the second.
    assert np.isnan(cleaned.step_1[:_KEY_EVERY]).all()
    after = np.arange(_KEY_EVERY + 1, _KEY_EVERY + 5)
    np.testing.assert_allclose(cleaned.step_1[after, 0], 18_000 + 0.5 * after)
    # The instrument's own stripes, and its stale-estimate drift, are gone.
    assert np.nanmax(sent) > 15_000
    without_bump = np.delete(cleaned.step_3, bump_frame, axis=0)
    assert np.isfinite(without_bump[1:]).all()
    assert np.nanmax(np.abs(without_bump - cleaning.PEDESTAL)) < 20
    # The ion signal survives at its own size.
    np.testing.assert_allclose(
        cleaned.step_3[bump_frame, 30:35], cleaning.PEDESTAL + 500, atol=20
    )


def test_step_1_leaves_out_frames_before_the_first_estimate() -> None:
    # Starts mid-range: the first 56 frames' estimate was never received.
    n = 3 * _KEY_EVERY
    sent, counter, tv = _recording(n, bump_frame=400, first_counter=200)
    cleaned = cleaning.clean_pixels(sent, counter, tv, np.zeros(n, dtype=int))
    first_key = _KEY_EVERY - 200
    assert np.isnan(cleaned.step_1[:first_key]).all()
    assert np.isfinite(cleaned.step_1[first_key:]).all()
    # Step 2 puts them on the same footing as everything else.
    assert np.isfinite(cleaned.step_2[1:]).all()


def test_each_recording_is_cleaned_on_its_own() -> None:
    n = 3 * _KEY_EVERY
    a, counter, tv = _recording(n, bump_frame=100)
    b = a + 1_000  # A second recording on a different level entirely.
    cleaned = cleaning.clean_pixels(
        np.concatenate([a, b]),
        np.concatenate([counter, counter]),
        np.concatenate([tv, tv]),
        np.repeat([0, 1], n),
    )
    alone = cleaning.clean_pixels(a, counter, tv, np.zeros(n, dtype=int))
    np.testing.assert_allclose(cleaned.step_3[:n], alone.step_3, equal_nan=True)


def test_unknown_voltages_leave_nothing_to_clean() -> None:
    sent, counter, _ = _recording(64, bump_frame=10)
    cleaned = cleaning.clean_pixels(
        sent, counter, np.full(64, -1), np.zeros(64, dtype=int)
    )
    for step in (cleaned.step_1, cleaned.step_2, cleaned.step_3):
        assert np.isnan(step).all()


def _frames_df(n: int, bump_frame: int, *, first_pixel_index: int = 0) -> pl.DataFrame:
    sent, counter, tv = _recording(n, bump_frame)
    return pl.DataFrame(
        {
            "collection_started_at": [_T0] * n,
            "collected_at": [
                _T0 + timedelta(milliseconds=31 * int(c)) for c in counter
            ],
            "frame_counter": counter,
            "first_pixel_index": [first_pixel_index] * n,
            "pixels": [json.dumps([int(v) for v in row]) for row in sent],
            "inner_dome_voltage_setting": tv,
            "board_temperature_c": [10.0] * n,
            "integration_period": [260] * n,
        }
    )


def test_run_writes_frames_with_each_steps_pixels(tmp_path: Path) -> None:
    n = 3 * _KEY_EVERY
    frames = _frames_df(n, bump_frame=300, first_pixel_index=10)
    # Out of order on disk: step 10 sorts by recording and counter.
    frames.reverse().write_parquet(tmp_path / step_9_pipeline.OUTPUT_FILENAME)

    step_10_pipeline.run(data_dir=tmp_path)

    out = pl.read_parquet(tmp_path / step_10_pipeline.OUTPUT_FILENAME)
    assert out.columns == [
        *frames.columns,
        *step_10_pipeline.CLEANED_PIXEL_COLUMNS,
        step_10_pipeline.NIGHT_REFERENCE_COLUMN,
        step_10_pipeline.FIXED_CALIBRATION_COLUMN,
        step_10_pipeline.LEVELS_RESTORED_COLUMN,
        *step_10_pipeline.MOMENT_COLUMNS.values(),
        *step_10_pipeline.STRENGTH_COLUMNS.values(),
    ]
    assert out["frame_counter"].to_list() == list(range(n))
    assert out["pixels"].to_list() == frames["pixels"].to_list()
    step_3 = json.loads(out["pixels_clean_step_3"][300])
    assert len(step_3) == _NPIX  # On the frame's own pixel indices.
    assert abs(step_3[32] - (cleaning.PEDESTAL + 500)) < 20
    # Step 1 is raw counts, from the first estimate frame the counters can
    # place (frame 0 has no frame before it).
    assert out["pixels_clean_step_1"][0] is None
    assert (
        json.loads(out["pixels_clean_step_1"][257])[0] == 18_128
    )  # Whole DN, as the frames are.


def test_run_needs_step_7(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="step_9"):
        step_10_pipeline.run(data_dir=tmp_path)


def test_mpi_vis_shows_each_cleaning_step() -> None:
    n = 3 * _KEY_EVERY
    frames = step_10_pipeline.add_cleaned_pixels(_frames_df(n, bump_frame=300))
    raw = mpi_strip.render_strip(frames, mode="raw")
    assert raw is not None
    step_3 = mpi_strip.render_strip(frames, mode="clean_step_3")
    assert step_3 is not None
    assert step_3.has_pixel_values
    assert step_3.intensity_high - step_3.intensity_low < 100
    value = step_3.pixel_value(300, 32)
    assert value is not None
    assert abs(value - (cleaning.PEDESTAL + 500)) < 20
    step_1 = mpi_strip.render_strip(frames, mode="clean_step_1")
    assert step_1 is not None
    assert step_1.pixel_value(257, 0) == 18_128  # Whole DN, as the frames are.
    # Raw is untouched by any of it.
    assert raw.pixel_value(1, 0) == cleaning.PEDESTAL


def test_mpi_vis_without_step_10_has_no_cleaned_values() -> None:
    strip = mpi_strip.render_strip(_frames_df(64, bump_frame=10), mode="clean_step_2")
    assert strip is not None
    assert not strip.has_pixel_values


# Inside two of the night reference's dark windows, and outside all of them.
_DARK_AT = (_T0, datetime(2026, 10, 29, 18, 0, tzinfo=UTC))
_LIT_AT = datetime(2026, 11, 14, 8, 33, tzinfo=UTC)


def _night_frames(  # noqa: PLR0913
    started_at: datetime,
    temperature: float,
    *,
    n: int = 4 * _KEY_EVERY,
    first_counter: int = 0,
    signal: float = 0.0,
    drift: float = 0.0,
) -> pl.DataFrame:
    """A recording as step 9 writes it: a dark pattern that's linear in
    temperature (and flat over the pixels its level is set on), a level that
    jumps at every estimate, and a steady ion `signal` on pixels 30-34.
    """
    counter = np.arange(first_counter, first_counter + n)
    pattern = np.zeros(_NPIX)
    pattern[10:-10] = 8 * (np.arange(_NPIX - 20) % 7) * (1 + temperature / 1000)
    pattern[30:35] += signal
    level = 18_000 + 100 * (counter // _KEY_EVERY) + drift * counter
    raw = level[:, None] + pattern
    sent = raw.copy()
    for k, ctr in enumerate(counter.tolist()):
        key = ctr - ctr % _KEY_EVERY - first_counter
        if key != k:
            # A range starting before the recording has one we never received.
            estimate = raw[key] if key >= 0 else 17_000
            sent[k] = raw[k] - estimate + cleaning.PEDESTAL
    return pl.DataFrame(
        {
            "collection_started_at": [started_at] * n,
            "collected_at": [
                started_at + timedelta(milliseconds=31 * k) for k in range(n)
            ],
            "frame_counter": counter,
            "first_pixel_index": [48] * n,
            "pixels": [json.dumps(row) for row in sent.tolist()],
            "inner_dome_voltage_setting": _target_voltages(n, first_counter),
            "board_temperature_c": [temperature / 128] * n,
            "integration_period": [260] * n,
        }
    )


def _night_reference_values(frames: pl.DataFrame, started_at: datetime) -> np.ndarray:
    """The night reference column for one recording of `frames`."""
    cleaned = step_10_pipeline.add_cleaned_pixels(frames).filter(
        pl.col("collection_started_at") == started_at
    )
    return np.array(
        [
            json.loads(v) if v else [np.nan] * _NPIX
            for v in cleaned[step_10_pipeline.NIGHT_REFERENCE_COLUMN]
        ],
        dtype=float,
    )


def _dark_recordings() -> list[pl.DataFrame]:
    return [_night_frames(_DARK_AT[0], 1000), _night_frames(_DARK_AT[1], 2000)]


def test_night_reference_keeps_a_steady_signal() -> None:
    lit = _night_frames(_LIT_AT, 1500, signal=500)
    frames = pl.concat([*_dark_recordings(), lit])

    expected = np.full(_NPIX, cleaning.PEDESTAL)
    expected[30:35] += 500
    night = _night_reference_values(frames, _LIT_AT)
    np.testing.assert_allclose(night, np.tile(expected, (lit.height, 1)), atol=0.2)
    # Which the local background takes away.
    local = step_10_pipeline.add_cleaned_pixels(lit)["pixels_clean_step_3"][600]
    assert abs(json.loads(local)[32] - cleaning.PEDESTAL) < 20


@pytest.mark.parametrize(
    ("first_counter", "not_received"),
    [
        (200, []),  # Starts ahead of the first estimate.
        (0, [512]),  # An estimate lost.
        (0, [512, 768]),  # Two in a row.
        (0, [511]),  # The frame before an estimate lost, so it has no column.
    ],
)
def test_night_reference_puts_back_ranges(
    first_counter: int, not_received: list[int]
) -> None:
    lit = _night_frames(_LIT_AT, 1500, first_counter=first_counter, n=1600, signal=500)
    lit = lit.filter(~pl.col("frame_counter").is_in(not_received))
    night = _night_reference_values(pl.concat([*_dark_recordings(), lit]), _LIT_AT)
    assert len(night) == lit.height
    np.testing.assert_allclose(night[:, 0], cleaning.PEDESTAL, atol=0.2)
    np.testing.assert_allclose(night[:, 32], cleaning.PEDESTAL + 500, atol=0.2)


def test_night_reference_hides_a_range_it_cannot_match() -> None:
    # Nothing at all of the range between, to match the last one's level by.
    lit = _night_frames(_LIT_AT, 1500, n=1600).filter(
        ~pl.col("frame_counter").is_between(512, 768)
    )
    night = _night_reference_values(pl.concat([*_dark_recordings(), lit]), _LIT_AT)
    unmatched = lit["frame_counter"].is_between(769, 1023).to_numpy()
    assert np.isnan(night[unmatched]).all()
    assert np.isfinite(night[~unmatched]).all()


def test_night_reference_takes_off_the_drift() -> None:
    frames = pl.concat(
        [
            _night_frames(_DARK_AT[0], 1000, n=200, drift=0.5),
            _night_frames(_LIT_AT, 1000, n=200, drift=0.5),
        ]
    )
    night = _night_reference_values(frames, _LIT_AT)
    np.testing.assert_allclose(night, cleaning.PEDESTAL, atol=0.2)


@pytest.mark.parametrize(
    "change",
    [
        pl.lit(1000).cast(pl.Int64).alias("integration_period"),
        pl.lit(40).cast(pl.Int64).alias("first_pixel_index"),
        pl.lit(None).cast(pl.Float64).alias("board_temperature_c"),
    ],
)
def test_night_reference_leaves_what_it_does_not_cover(change: pl.Expr) -> None:
    lit = _night_frames(_LIT_AT, 1500).with_columns(change)
    night = _night_reference_values(pl.concat([*_dark_recordings(), lit]), _LIT_AT)
    assert np.isnan(night).all()


def test_night_reference_needs_its_dark_recordings() -> None:
    night = _night_reference_values(_night_frames(_LIT_AT, 1500), _LIT_AT)
    assert np.isnan(night).all()


def test_no_frames_still_get_the_night_reference_column() -> None:
    out = step_10_pipeline.add_cleaned_pixels(_night_frames(_LIT_AT, 1500).clear())
    assert step_10_pipeline.NIGHT_REFERENCE_COLUMN in out.columns


def test_mpi_vis_shows_the_night_reference() -> None:
    frames = step_10_pipeline.add_cleaned_pixels(
        pl.concat([*_dark_recordings(), _night_frames(_LIT_AT, 1500, signal=500)])
    ).filter(pl.col("collection_started_at") == _LIT_AT)
    strip = mpi_strip.render_strip(frames, mode="clean_night_reference")
    assert strip is not None
    value = strip.pixel_value(300, 48 + 32)
    assert value is not None
    assert abs(value - 2500) < 0.2


def _reference_frames(frames: pl.DataFrame):  # noqa: ANN202 -- a private type.
    """`frames` as the night reference and fixed calibration read them."""
    frames = frames.sort("collection_started_at", "frame_counter")
    first_pixel, pixels = step_10_pipeline.pixel_matrix(frames)
    recording = (
        frames["collection_started_at"].rank("dense").to_numpy().astype(np.int64)
    )
    *_, reference = step_10_pipeline.reference_frames(
        frames, pixels, first_pixel, recording
    )
    assert reference is not None
    return reference


def test_fixed_calibration_matches_the_night_reference_on_its_own() -> None:
    lit = _night_frames(_LIT_AT, 1500, signal=500)
    stored = json.loads(
        json.dumps(
            fixed_calibration.fit_calibration(
                _reference_frames(pl.concat(_dark_recordings()))
            )
        )
    )
    alone = fixed_calibration.clean_with_fixed_calibration(
        _reference_frames(lit), fixed_calibration.backgrounds_from(stored)
    )
    night = _night_reference_values(pl.concat([*_dark_recordings(), lit]), _LIT_AT)
    np.testing.assert_allclose(alone, night, atol=0.2)


def test_fixed_calibration_needs_no_other_recording() -> None:
    cleaned = step_10_pipeline.add_cleaned_pixels(_night_frames(_LIT_AT, 1500))
    assert cleaned[step_10_pipeline.NIGHT_REFERENCE_COLUMN].is_null().all()
    assert cleaned[step_10_pipeline.FIXED_CALIBRATION_COLUMN].is_not_null().all()


def test_stored_calibration_covers_both_periods() -> None:
    stored = json.loads(fixed_calibration.CALIBRATION_PATH.read_text())
    assert set(stored["backgrounds"]) == {"260", "1000"}
    for bg in stored["backgrounds"].values():
        assert len(bg["pattern"]) == len(bg["per_count"]) == _NPIX


def test_restoring_levels_joins_the_re_zeros_and_keeps_everything_else() -> None:
    n = 4 * _KEY_EVERY
    sent, counter, tv = _recording(n, bump_frame=600)
    # `_recording`'s raw counts.
    raw = 18_000 + 0.5 * counter[:, None] + 3.0 * np.arange(_NPIX)[None, :]
    raw[600, 30:35] += 500
    keys = np.arange(_KEY_EVERY, n, _KEY_EVERY)
    # As in flight: each estimate reads an even amount off what was taken off.
    sent[keys] += np.array([-200.0, 100.0, -150.0])[:, None]

    out = levels_restored.restore_levels(sent, counter, tv, np.zeros(n, dtype=int))

    assert np.isfinite(out).all()  # The range ahead of the first is put back.
    # Raw counts up to one constant: drift, tilt and the bump all kept, no
    # steps. Within 20 DN: matching across each estimate lags the 0.5 DN/frame
    # drift by ~5 DN.
    offset = np.delete(out - raw, keys, axis=0)
    assert np.ptp(offset) < 20
    assert abs(out[600, 32] - out[599, 32] - 500.5) < 1


def test_mpi_vis_shows_levels_restored() -> None:
    frames = step_10_pipeline.add_cleaned_pixels(_frames_df(3 * _KEY_EVERY, 300))
    assert frames[step_10_pipeline.LEVELS_RESTORED_COLUMN].is_not_null().all()
    strip = mpi_strip.render_strip(frames, mode="levels_restored")
    assert strip is not None
    value = strip.pixel_value(300, 0)
    assert value is not None
    assert abs(value - (18_000 + 0.5 * 300)) < 20


def test_mpi_vis_shows_levels_restored_minus_median() -> None:
    frames = step_10_pipeline.add_cleaned_pixels(_frames_df(3 * _KEY_EVERY, 300))
    restored_strip = mpi_strip.render_strip(frames, mode="levels_restored")
    strip = mpi_strip.render_strip(frames, mode="levels_restored_minus_median")
    assert restored_strip is not None
    assert strip is not None
    values = restored_strip.pixel_values
    np.testing.assert_allclose(
        strip.pixel_values, values - np.nanmedian(values, axis=0), equal_nan=True
    )


def test_signal_moment_is_the_centroid_above_the_baseline() -> None:
    values = np.full((3, 5), cleaning.PEDESTAL)
    values[0, 1] += 100
    values[0, 3] += 300
    values[1] -= 50  # Below the baseline only: no signal.
    values[2, :] = np.nan
    moment = step_10_pipeline.signal_moment(values, 10, cleaning.PEDESTAL)
    np.testing.assert_allclose(moment, [12.5, np.nan, np.nan])


def test_moments_find_the_bump() -> None:
    lit = _night_frames(_LIT_AT, 1500, signal=500)
    frames = step_10_pipeline.add_cleaned_pixels(
        pl.concat([*_dark_recordings(), lit])
    ).filter(pl.col("collection_started_at") == lit["collection_started_at"][0])
    moments = frames[
        step_10_pipeline.MOMENT_COLUMNS[step_10_pipeline.NIGHT_REFERENCE_COLUMN]
    ]
    assert moments.is_not_null().all()
    # Pixels 30-34 of the strip, which starts at 48.
    np.testing.assert_allclose(moments.to_numpy(), 48 + 32, atol=0.05)
    # The bump's 5 pixels of 500 DN (noise-free, so nothing else above).
    strengths = frames[
        step_10_pipeline.STRENGTH_COLUMNS[step_10_pipeline.NIGHT_REFERENCE_COLUMN]
    ]
    np.testing.assert_allclose(strengths.to_numpy(), 5 * 500, atol=10)
    empty = step_10_pipeline.add_cleaned_pixels(lit.clear())
    assert {
        *step_10_pipeline.MOMENT_COLUMNS.values(),
        *step_10_pipeline.STRENGTH_COLUMNS.values(),
    } <= set(empty.columns)


def test_no_values_has_no_strength() -> None:
    frames = step_10_pipeline.add_cleaned_pixels(_frames_df(3 * _KEY_EVERY, 300))
    strength = frames[
        step_10_pipeline.STRENGTH_COLUMNS[step_10_pipeline.NIGHT_REFERENCE_COLUMN]
    ]
    # No night reference here (no dark recordings): no values, so null.
    assert strength.is_null().all()
