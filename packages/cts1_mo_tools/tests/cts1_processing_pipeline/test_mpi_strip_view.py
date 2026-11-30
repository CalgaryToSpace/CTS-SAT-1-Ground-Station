from datetime import UTC, datetime
from typing import Any

import pytest
from cts1_mo_tools.cts1_processing_pipeline.web_ui import mpi_strip
from cts1_mo_tools.cts1_processing_pipeline.web_ui.mpi_strip_view import (
    _mode_for,  # pyright: ignore[reportPrivateUsage]
    _next_zoom,  # pyright: ignore[reportPrivateUsage]
    _valid_settings,  # pyright: ignore[reportPrivateUsage]
    collection_key,
)


def test_collection_key_is_millisecond_iso_utc() -> None:
    started_at = datetime(2026, 7, 21, 17, 23, 0, 208_000, tzinfo=UTC)
    assert collection_key(started_at) == "2026-07-21T17:23:00.208Z"
    # Zero-padded, and sub-millisecond digits dropped.
    started_at = datetime(2026, 7, 21, 17, 23, 0, 5_999, tzinfo=UTC)
    assert collection_key(started_at) == "2026-07-21T17:23:00.005Z"


@pytest.mark.parametrize(
    ("current", "direction", "expected"),
    [
        # A long collection: fit-width (0.5 px/frame) is below 1x.
        ("fit", 1, 1),
        (1, -1, "fit"),
        (2, 1, 4),
        (4, -1, 2),
        (8, 1, None),
        ("fit", -1, None),
    ],
)
def test_next_zoom_long_collection(
    current: int | str, direction: int, expected: int | str | None
) -> None:
    got = _next_zoom(current, direction=direction, client_width=1000, column_count=2000)
    assert got == expected


@pytest.mark.parametrize(
    ("current", "direction", "expected"),
    [
        # A short collection: fit-width (3.33 px/frame) sits between 2x and 4x.
        ("fit", 1, 4),
        ("fit", -1, 2),
        (2, 1, "fit"),
        (4, -1, "fit"),
        (1, -1, None),
    ],
)
def test_next_zoom_short_collection(
    current: int | str, direction: int, expected: int | str | None
) -> None:
    got = _next_zoom(current, direction=direction, client_width=1000, column_count=300)
    assert got == expected


@pytest.mark.parametrize(
    ("changes", "mode"),
    [
        ({}, "clean_fixed_calibration"),
        # Raw DN has no baseline choice.
        ({"values": "raw", "baseline": "minus_median"}, "raw"),
        ({"values": "levels_restored"}, "levels_restored"),
        (
            {"values": "levels_restored", "baseline": "minus_median"},
            "levels_restored_minus_median",
        ),
        ({"values": "cleaned"}, "clean_fixed_calibration"),
        ({"values": "cleaned", "method": "local_background"}, "clean_step_3"),
        (
            {
                "values": "cleaned",
                "method": "local_background",
                "clean_step": "clean_step_1",
            },
            "clean_step_1",
        ),
        (
            {"values": "cleaned", "method": "clean_night_reference"},
            "clean_night_reference",
        ),
        (
            # The steps only apply to the local background.
            {
                "values": "cleaned",
                "method": "clean_fixed_calibration",
                "clean_step": "clean_step_1",
            },
            "clean_fixed_calibration",
        ),
        # A hidden choice is kept, but changes nothing.
        (
            {"baseline": "minus_median", "values": "cleaned"},
            "clean_fixed_calibration",
        ),
    ],
)
def test_each_choice_picks_a_mode(changes: dict[str, Any], mode: str) -> None:
    assert _mode_for(_valid_settings(changes)) == mode


def test_every_mode_can_be_picked() -> None:
    picked = {
        _mode_for(
            _valid_settings({"values": v, "baseline": b, "method": m, "clean_step": c})
        )
        for v in ("raw", "levels_restored", "cleaned")
        for b in ("keep", "minus_median")
        for m in (
            "local_background",
            "clean_night_reference",
            "clean_fixed_calibration",
        )
        for c in ("clean_step_1", "clean_step_2", "clean_step_3")
    }
    assert picked == set(mpi_strip.IntensityMode.__args__)


@pytest.mark.parametrize(
    "saved",
    [None, "junk", {"values": "clean_night_reference"}, {"range": "huge", "values": 3}],
)
def test_stale_saved_settings_fall_back_to_defaults(saved: Any) -> None:
    assert _mode_for(_valid_settings(saved)) == "clean_fixed_calibration"
    assert _valid_settings(saved)["range"] == "typical"


def test_saved_settings_are_kept() -> None:
    saved = {"values": "cleaned", "method": "clean_fixed_calibration", "range": "full"}
    assert _valid_settings(saved) | saved == _valid_settings(saved)
