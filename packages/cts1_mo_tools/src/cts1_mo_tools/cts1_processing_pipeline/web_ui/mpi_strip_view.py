"""The "MPI Vis" page: a list of every MPI collection on the left, and
the selected one's frames as a long strip -- see `mpi_strip` for the image
itself -- with a readout of whatever frame, pixel and housekeeping value is
under the mouse. Above it, every field of the collection's
`mpi_collections.parquet` row; under it, the extended beacons' attitude
estimate and magnetic field over the recording, placed by time on the
strip's columns so they line up with it at any zoom.

The selected collection is kept in the page's URL (`?collection=<start
time>`, see `collection_key`), so a link to it opens it directly, and the
browser's back/forward buttons step between the collections viewed.

It's its own page, rather than part of the MPI Data page, so it doesn't
wait on (or compete for the CPU with) that page's collection timeline --
the slowest thing on it, especially while the pipeline's running.

Each collection's frames are decoded once (`mpi_strip.prepare_frames`),
and each strip image rendered once per value setting at 1 image pixel per
frame: the fixed zooms just stretch it in the browser (pixelated), so
changing the zoom never waits on the server.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = [
    "COLLECTION_QUERY_PARAM",
    "DEFAULT_INTENSITY_MODE",
    "MPI_VIS_PATH",
    "build_mpi_vis_page",
    "collection_key",
    "vis_page_url",
]

import contextlib
import html
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import numpy as np
import orjson
import polars as pl
from nicegui import app, run, ui

from cts1_mo_tools.cts1_processing_pipeline.step_5_collect_satellite_telemetry import (
    pipeline as step_5_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_7_list_satellite_files import (
    pipeline as step_7_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_10_clean_mpi_frames import (
    cleaning as step_10_cleaning,
)
from cts1_mo_tools.cts1_processing_pipeline.step_10_clean_mpi_frames import (
    night_reference as step_10_night_reference,
)
from cts1_mo_tools.plural import plural

from . import data as beacon_data
from . import mpi_collection_fields as fields
from . import mpi_collections, mpi_strip
from .layout import page_shell
from .preview_image_route import preview_image_url

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from datetime import datetime
    from pathlib import Path

    from nicegui.events import GenericEventArguments

# Image pixels across per frame -- or "fit": the whole strip scaled to the
# dialog's width (horizontally only, so the detector rows stay legible).
_FIT = "fit"
_ZOOMS: dict[int | str, str] = {_FIT: "Fit width", 1: "1x", 2: "2x", 4: "4x", 8: "8x"}
_DEFAULT_ZOOM = _FIT
# "Fit width" renders the strip at least this wide (if it can), so the
# browser scales it down to fit, averaging columns, rather than blurring up.
_FIT_RENDER_WIDTH_PX = 2560
# Roughly how many time-axis labels a fit-width strip gets.
_FIT_TICK_COUNT = 10
# Marks the strip's horizontally-scrolling container, for the wheel handler.
_SCROLLER_CLASS = "mpi-strip-scroller"
# Marks the strip's image (its tiles, side by side) inside that container.
_CANVAS_CLASS = "mpi-strip-canvas"
# Emitted on the strip's container by Ctrl+scroll -- see `_install_wheel_handler`.
_WHEEL_ZOOM_EVENT = "strip_wheel_zoom"
# Where a re-rendered strip should be scrolled to: `(fraction, viewport)`
# puts `fraction` of the way along the strip at `viewport` of the way across
# the visible part (0.5 = centered).
_ScrollAnchor = tuple[float, float]

# Time-axis labels closer than this fraction of their usual spacing are
# skipped, so they don't overlap.
_MIN_TICK_GAP_FRACTION = 0.7
_NIGHT_REFERENCE: mpi_strip.IntensityMode = "clean_night_reference"
_FIXED_CALIBRATION: mpi_strip.IntensityMode = "clean_fixed_calibration"
# The raw counts with only the instrument's re-zeroing out, alone or minus
# each pixel's median.
_LEVELS_RESTORED: mpi_strip.IntensityMode = "levels_restored"
_LEVELS_RESTORED_MINUS_MEDIAN: mpi_strip.IntensityMode = "levels_restored_minus_median"
_LEVELS_RESTORED_MODES = (_LEVELS_RESTORED, _LEVELS_RESTORED_MINUS_MEDIAN)
# What the strip's colours show is picked in up to three steps: the "Values"
# (`_VALUES`); for levels-restored values, the "Per-Pixel Baseline"
# (`_BASELINES`); for cleaned ones, the "Cleaning Method" (`_METHODS`) --
# and for the local background method, the "Cleaning Steps Applied"
# (`_CLEAN_STEPS`). See `_mode_for`.
_CLEANED = "cleaned"
_VALUES: dict[str, str] = {
    "raw": "Raw DN",
    "levels_restored": "Raw, levels restored",
    _CLEANED: "Cleaned",
}
_BASELINES: dict[str, str] = {
    "keep": "As measured",
    "minus_median": "Minus each pixel's median",
}
_LOCAL_BACKGROUND = "local_background"
_METHODS: dict[str, str] = {
    _LOCAL_BACKGROUND: "Local background",
    _NIGHT_REFERENCE: "Night reference",
    _FIXED_CALIBRATION: "Fixed calibration",
}
# The mode for levels-restored values, by baseline.
_LEVELS_RESTORED_BY_BASELINE: dict[str, mpi_strip.IntensityMode] = {
    "keep": _LEVELS_RESTORED,
    "minus_median": _LEVELS_RESTORED_MINUS_MEDIAN,
}
# The cleaning steps are cumulative, so each choice is a run of them.
_CLEAN_STEPS: dict[mpi_strip.IntensityMode, str] = {
    "clean_step_1": "Step 1",
    "clean_step_2": "Steps 1-2",
    "clean_step_3": "Steps 1-3",
}
_DEFAULT_CLEAN_STEP: mpi_strip.IntensityMode = "clean_step_3"
_PEDESTAL_TEXT = f"{step_10_cleaning.PEDESTAL:,.0f} DN"
# Each kind of values' name as the controls pick it, for the explanations --
# from the controls' own labels, so they stay in step.
_RAW_NAME = f'"{_VALUES["raw"]}"'
_LEVELS_RESTORED_NAME = f'"{_VALUES["levels_restored"]}"'
_LOCAL_BACKGROUND_NAME = f'"{_VALUES[_CLEANED]} → {_METHODS[_LOCAL_BACKGROUND]}"'
_NIGHT_REFERENCE_NAME = f'"{_VALUES[_CLEANED]} → {_METHODS[_NIGHT_REFERENCE]}"'
_FIXED_CALIBRATION_NAME = f'"{_VALUES[_CLEANED]} → {_METHODS[_FIXED_CALIBRATION]}"'
_NIGHT_REFERENCE_PIXELS_TEXT = (
    f"{step_10_night_reference.FIRST_PIXEL}-"
    f"{step_10_night_reference.FIRST_PIXEL + step_10_night_reference.PIXEL_COUNT - 1}"
)
_DOME_SWEEP_WARNING = (
    f"{_LOCAL_BACKGROUND_NAME} only works if the MPI's inner dome voltage "
    "sweep works. In flight it doesn't, so this also removes any steady ion "
    "signal."
)
# Step texts shared between methods, less the note on which others share them.
_UNDO_AND_REBUILD_TEXT = (
    "Adds each 256-frame block's background frame (the bright stripe in "
    f"{_RAW_NAME}) back onto the block's frames and removes the "
    f"{_PEDESTAL_TEXT} offset, giving raw counts. A block whose background "
    "frame is missing is rebuilt by matching the frames either side; if that "
    "fails, it's blank."
)
_DARK_BACKGROUND_TEXT = (
    "one per integration period (260 and 1000), made of a per-pixel pattern, "
    "each pixel's change with board temperature, and a drift with the frame "
    "counter."
)
_MATCH_AND_SET_LEVEL_TEXT = (
    "Shifts each block so its first 10 frames match the last 10 frames of "
    "the block before, then shifts the whole recording so the median of the "
    f"10 pixels at each end of the strip is {_PEDESTAL_TEXT}."
)
_DARK_BACKGROUND_LIMITS_TEXT = (
    f"Only pixels {_NIGHT_REFERENCE_PIXELS_TEXT} at integration periods 260 "
    "and 1000. The background was measured at board temperatures of 4-25 °C "
    "(260) and 16-32 °C (1000); outside those, it's extrapolated."
)
# Each method's steps, for its explanation: (name, what it does).
_LOCAL_BACKGROUND_STEP_TEXTS: tuple[tuple[str, str], ...] = (
    (
        "Undo the instrument's subtraction",
        "Adds the last background frame (the bright stripe in "
        f"{_RAW_NAME}) back onto each frame and removes the {_PEDESTAL_TEXT} "
        "offset, giving raw counts. Frames before the first background frame "
        f"are blank. Like step 1 of {_LEVELS_RESTORED_NAME}, "
        f"{_NIGHT_REFERENCE_NAME} and {_FIXED_CALIBRATION_NAME}, but without "
        "rebuilding blocks whose background frame is missing.",
    ),
    (
        "Detrend each frame",
        "Subtracts a straight line fitted through each frame's first two and "
        f"last two pixels, then adds {_PEDESTAL_TEXT}.",
    ),
    (
        "Subtract a local background",
        "Subtracts, pixel by pixel, the median of the 0 V frames of the "
        f"{step_10_cleaning.BACKGROUND_WINDOW_IMAGES} nearest sweeps, then adds "
        f"{_PEDESTAL_TEXT}.",
    ),
)
_LEVELS_RESTORED_STEP_TEXTS: tuple[tuple[str, str], ...] = (
    (
        "Undo the instrument's subtraction",
        f"{_UNDO_AND_REBUILD_TEXT} Same as step 1 of {_NIGHT_REFERENCE_NAME} "
        f"and {_FIXED_CALIBRATION_NAME}.",
    ),
    (
        "Match the levels",
        "Shifts each block so its first 10 frames match the last 10 frames of "
        "the block before. The first block isn't shifted, so values stay in "
        f"raw counts. {_NIGHT_REFERENCE_NAME} and {_FIXED_CALIBRATION_NAME} "
        "do the same in their step 3, after subtracting their background, "
        f"then set the level to {_PEDESTAL_TEXT}.",
    ),
)
_NIGHT_REFERENCE_STEP_TEXTS: tuple[tuple[str, str], ...] = (
    (
        "Undo the instrument's subtraction",
        f"{_UNDO_AND_REBUILD_TEXT} Same as step 1 of {_LEVELS_RESTORED_NAME} "
        f"and {_FIXED_CALIBRATION_NAME}.",
    ),
    (
        "Subtract the night reference",
        "Subtracts a background fitted, each time pipeline step 10 runs, from "
        f"dark frames in past recordings: {_DARK_BACKGROUND_TEXT} "
        f"{_FIXED_CALIBRATION_NAME} subtracts a stored copy of it.",
    ),
    (
        "Match the levels",
        f"{_MATCH_AND_SET_LEVEL_TEXT} Same as step 3 of "
        f"{_FIXED_CALIBRATION_NAME}. {_LEVELS_RESTORED_NAME} matches blocks "
        f"the same way, but with no background subtracted or {_PEDESTAL_TEXT} "
        "level set.",
    ),
)
_FIXED_CALIBRATION_STEP_TEXTS: tuple[tuple[str, str], ...] = (
    (
        "Undo the instrument's subtraction",
        f"{_UNDO_AND_REBUILD_TEXT} Same as step 1 of {_LEVELS_RESTORED_NAME} "
        f"and {_NIGHT_REFERENCE_NAME}.",
    ),
    (
        "Subtract the stored background",
        "Subtracts the background stored in pipeline step 10's "
        f"`fixed_calibration.json`: {_DARK_BACKGROUND_TEXT} It's the background "
        f"{_NIGHT_REFERENCE_NAME} fits each run, stored once.",
    ),
    (
        "Match the levels",
        f"{_MATCH_AND_SET_LEVEL_TEXT} Same as step 3 of "
        f"{_NIGHT_REFERENCE_NAME}. {_LEVELS_RESTORED_NAME} matches blocks the "
        f"same way, but with no background subtracted or {_PEDESTAL_TEXT} "
        "level set.",
    ),
)
# What each kind of values needs, for when a collection has none.
_DARK_BACKGROUND_NEEDS = (
    f"pixels {_NIGHT_REFERENCE_PIXELS_TEXT}, integration period 260 or 1000, "
    "a board temperature and a background frame in the recording"
)
_NEEDS: dict[mpi_strip.IntensityMode, str] = {
    _NIGHT_REFERENCE: f"{_NIGHT_REFERENCE_NAME} needs {_DARK_BACKGROUND_NEEDS}, "
    "and the dark recordings it's fitted on in the data. Otherwise, ",
    _FIXED_CALIBRATION: f"{_FIXED_CALIBRATION_NAME} needs "
    f"{_DARK_BACKGROUND_NEEDS}. Otherwise, ",
    **dict.fromkeys(
        _LEVELS_RESTORED_MODES,
        f"{_LEVELS_RESTORED_NAME} needs a background frame in the recording. "
        "Otherwise, ",
    ),
}
_RANGES: dict[mpi_strip.IntensityRange, str] = {
    "typical": "Scale to typical frames",
    "full": "Scale to all frames",
}
# The value choices, remembered per browser (in `app.storage.user`) so they
# carry over to the next recording viewed, on this page or a later visit:
# each control's options, and its value until one's picked.
_SETTINGS_STORAGE_KEY = "mpi_vis_values"
_SETTING_OPTIONS: dict[str, dict[Any, str]] = {
    "values": _VALUES,
    "baseline": _BASELINES,
    "method": _METHODS,
    "clean_step": _CLEAN_STEPS,
    "range": _RANGES,
}
_DEFAULT_SETTINGS: dict[str, Any] = {
    "values": _CLEANED,
    "baseline": "keep",
    "method": _FIXED_CALIBRATION,
    "clean_step": _DEFAULT_CLEAN_STEP,
    "range": "typical",
}
# Roughly how far apart (in screen pixels) the time axis's labels are.
_TICK_SPACING_PX = 160
_LABEL_COLUMN_WIDTH = "17rem"
# A faint divider between a toggle's adjacent options, which otherwise run
# together into one line of text. Translucent grey, so it suits dark mode too.
_TOGGLE_CLASS = "mpi-vis-toggle"
# The hover readout: a tooltip following the mouse over the strip.
_READOUT_CLASS = "mpi-strip-readout"
_TOGGLE_CSS = f"""
    .{_TOGGLE_CLASS} > .q-btn + .q-btn {{
        border-left: 1px solid rgba(128, 128, 128, 0.3);
    }}
    .{_READOUT_CLASS} {{
        position: fixed; z-index: 6000; pointer-events: none; display: none;
        padding: 0.5rem 0.75rem; border-radius: 6px; max-width: 28rem;
        background: white; border: 1px solid rgba(128, 128, 128, 0.4);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }}
    .body--dark .{_READOUT_CLASS} {{ background: var(--q-dark); }}
    .{_READOUT_CLASS}[data-pinned] {{
        pointer-events: auto; user-select: text; cursor: text;
        border: 2px solid var(--q-primary);
    }}
"""


def _time_text(value: Any) -> str:
    return f"{value:%H:%M:%S.%f}"[:-3]


def _band_value_text(band: mpi_strip.Band, value: Any) -> str:
    if value is None:
        return f"{band.label}: ?"
    unit = f" {band.unit}" if band.unit else ""
    return f"{band.label}: {value:{band.format}}{unit}"


def _pixel_value_text(mode: mpi_strip.IntensityMode, value: float | None) -> str:
    """A pixel's value in the readout, as `mode` shows it."""
    if value is None:
        return "none"
    if mode == _LEVELS_RESTORED_MINUS_MEDIAN:
        number = f"{value:+.0f}"
    elif mode in (_NIGHT_REFERENCE, _FIXED_CALIBRATION) or mode in _CLEAN_STEPS:
        number = f"{value:.1f}"
    else:
        number = f"{value:.0f}"
    suffixes = {
        _LEVELS_RESTORED_MINUS_MEDIAN: " vs its median (raw, levels restored)",
        _LEVELS_RESTORED: " (raw, levels restored)",
        _NIGHT_REFERENCE: " (cleaned, night reference)",
        _FIXED_CALIBRATION: " (cleaned, fixed calibration)",
        **{m: f" (cleaned, {steps})" for m, steps in _CLEAN_STEPS.items()},
    }
    return f"{number} DN{suffixes.get(mode, '')}"


def _readout_lines(
    strip: mpi_strip.MpiStrip,
    frames: list[dict[str, Any]],
    mode: mpi_strip.IntensityMode,
    image_x: float,
    image_y: float,
) -> list[tuple[str, bool]] | None:
    """What's under the mouse at (`image_x`, `image_y`), for display: one
    `(text, is_under_mouse)` per line, the detector pixel or band the mouse
    is directly over marked. Lines stay in a fixed order (and the pixel line
    is always there), so the list doesn't jump about as the mouse moves.
    """
    column = strip.column_at(image_x)
    if column is None:
        return None
    if column.kind == "separator":
        return [("Between two recordings merged into this collection.", False)]
    if column.kind == "missing" or column.frame_index is None:
        return [(f"Frame {column.frame_counter}: not received.", False)]
    frame = frames[column.frame_index]
    lines = [
        (f"Frame {column.frame_counter}", False),
        (
            f"File offset: {frame['file_offset']:,} B (0x{frame['file_offset']:X})",
            False,
        ),
        (
            f"{frame['collected_at']:%Y-%m-%d} {_time_text(frame['collected_at'])} UTC",
            False,
        ),
    ]
    pixel = strip.pixel_index_at(image_y)
    if pixel is None:
        lines.append(("Pixel: -", False))
    else:
        value = strip.pixel_value(column.frame_index, pixel)
        lines.append((f"Pixel {pixel}: {_pixel_value_text(mode, value)}", True))
    band = strip.band_at(image_y)
    lines += [
        (
            _band_value_text(b, frame.get(b.column)),
            band is not None and band.band == b,
        )
        for b in mpi_strip.BANDS
    ]
    lines.append(
        (f"{frame['timing_method']} (sync {frame['time_sync_source']})", False)
    )
    return lines


def _readout_html(lines: list[tuple[str, bool]]) -> str:
    """`lines` (see `_readout_lines`) as a bulleted list, the one under the
    mouse in bold.
    """
    items = "".join(
        f"<li><b>{html.escape(text)}</b></li>"
        if bold
        else f"<li>{html.escape(text)}</li>"
        for text, bold in lines
    )
    return f'<ul class="list-disc pl-5 m-0">{items}</ul>'


def _legend(gradient_css: str, low: str, high: str) -> None:
    with ui.row().classes("items-center gap-1 no-wrap"):
        ui.label(low).classes("text-xs")
        ui.element("div").style(
            f"background: {gradient_css}; width: 8rem; height: 0.75rem; "
            "border-radius: 2px"
        )
        ui.label(high).classes("text-xs")


def _labels_column(strip: mpi_strip.MpiStrip) -> None:
    """The strip's row labels, at the same heights as the rows themselves."""

    def label(text: str, top: float, height: float, classes: str = "") -> None:
        ui.label(text).classes(f"absolute text-xs truncate w-full {classes}").style(
            f"top: {top}px; height: {height}px; line-height: {height}px"
        )

    last_pixel = strip.first_pixel_index + strip.pixel_count - 1
    with (
        ui.element("div")
        .classes("relative flex-none")
        .style(f"width: {_LABEL_COLUMN_WIDTH}; height: {strip.height}px")
    ):
        label(f"Pixel {strip.first_pixel_index}", 0, 16)
        label("Detector pixels", strip.detector_height / 2 - 8, 16, "font-bold")
        label(f"Pixel {last_pixel}", strip.detector_height - 16, 16)
        for band in strip.bands:
            text = f"{band.band.label} ({band.range_text()})"
            label(text, band.top, mpi_strip.BAND_HEIGHT)


def _time_axis(
    strip: mpi_strip.MpiStrip, frames: list[dict[str, Any]], zoom: int | None
) -> None:
    """Times (UTC) under the strip, every `_TICK_SPACING_PX` or so at `zoom`
    screen pixels per column (or `_FIT_TICK_COUNT` labels across, for a
    fit-width strip, `zoom` None) -- each the time
    of the first frame received at or after its position. A label that would
    land too close to the previous one (e.g. right after a run of missing
    frames) is skipped, so labels never overlap.
    """
    column_count = len(strip.columns)
    if zoom is None:
        every = max(1, math.ceil(column_count / _FIT_TICK_COUNT))
    else:
        every = max(1, math.ceil(_TICK_SPACING_PX / zoom))
    width = "100%" if zoom is None else f"{column_count * zoom}px"
    min_gap = every * _MIN_TICK_GAP_FRACTION
    last_labelled: int | None = None
    with (
        ui.element("div").classes("relative").style(f"width: {width}; height: 1.25rem")
    ):
        for start in range(0, len(strip.columns), every):
            column = next(
                (
                    (i, c)
                    for i, c in enumerate(strip.columns[start : start + every], start)
                    if c.frame_index is not None
                ),
                None,
            )
            if column is None:
                continue
            i, c = column
            assert c.frame_index is not None
            if last_labelled is not None and i - last_labelled < min_gap:
                continue
            last_labelled = i
            left = f"{i / column_count * 100:.3f}%" if zoom is None else f"{i * zoom}px"
            ui.label(_time_text(frames[c.frame_index]["collected_at"])[:8]).classes(
                "absolute text-xs text-grey whitespace-nowrap"
            ).style(f"left: {left}; border-left: 1px solid; padding-left: 2px")


def _strip_canvas(
    strip: mpi_strip.MpiStrip, filename: str, zoom: int | None
) -> ui.element:
    """The strip's image -- its tiles side by side -- at `zoom` screen pixels
    per column (or fit to the width, for None), with a crosshair that follows
    the mouse (drawn in the browser, so it never waits on the server).
    """
    fit = zoom is None
    # Sized up front (its height is always 1:1), so the layout -- and the
    # page's vertical scroll -- doesn't collapse while it loads. Stretched
    # horizontally only; the mouse readout still maps back to image pixels
    # on each axis separately.
    width = "100%" if fit else f"{len(strip.columns) * zoom}px"
    # Nearest-neighbour, so each frame stays a crisp column. (A fit-width
    # strip's shrunk to about its shown width by the server, averaging
    # columns, so it's barely resampled either way.)
    rendering = "auto" if fit else "pixelated"
    stem = filename.removesuffix(".png")
    with (
        ui.element("div")
        .classes(f"{_CANVAS_CLASS} relative flex no-wrap")
        .style(f"width: {width}; height: {strip.height}px; cursor: crosshair")
    ) as canvas:
        for i, (png, tile_width) in enumerate(
            zip(strip.tiles, strip.tile_widths, strict=True)
        ):
            url = preview_image_url(png, "image/png", f"{stem}_{i}.png")
            ui.element("img").props(f'src="{url}" draggable="false"').style(
                f"display: block; flex: none; height: 100%; "
                f"width: {tile_width / strip.width * 100:.6f}%; "
                f"image-rendering: {rendering}; pointer-events: none"
            )
        line = "position: absolute; pointer-events: none; display: none; "
        line += "background: rgba(255, 255, 255, 0.5)"
        cross_x = ui.element("div").style(f"{line}; top: 0; bottom: 0; width: 1px")
        cross_y = ui.element("div").style(f"{line}; left: 0; right: 0; height: 1px")
    canvas.on(
        "mousemove",
        js_handler=f"""(e) => {{
            const r = getHtmlElement({canvas.id}).getBoundingClientRect();
            const x = getHtmlElement({cross_x.id}), y = getHtmlElement({cross_y.id});
            x.style.left = (e.clientX - r.left) + 'px';
            y.style.top = (e.clientY - r.top) + 'px';
            x.style.display = y.style.display = 'block';
        }}""",
    )
    canvas.on(
        "mouseleave",
        js_handler=f"""() => {{
            getHtmlElement({cross_x.id}).style.display = 'none';
            getHtmlElement({cross_y.id}).style.display = 'none';
        }}""",
    )
    return canvas


# The ADCS chart under the strip: one panel per vector, each (title,
# ((column, series name), ...)), coloured in order by `_ADCS_COLORS`.
_ADCS_PANELS = (
    (
        "Attitude estimate (°)",
        (
            ("adcs_estimated_roll_angle_deg", "Roll"),
            ("adcs_estimated_pitch_angle_deg", "Pitch"),
            ("adcs_estimated_yaw_angle_deg", "Yaw"),
        ),
    ),
    (
        "Magnetic field, body (µT)",
        tuple(
            (column, f"B{axis}")
            for column, axis in zip(
                beacon_data.MAGNETIC_FIELD_COLUMNS, "xyz", strict=True
            )
        ),
    ),
    (
        "Coarse sun sensors (raw)",
        tuple(beacon_data.COARSE_SUN_SENSORS.items()),
    ),
)
# x/y/z in red/green/blue, then more for the sun sensors.
_ADCS_COLORS = (
    "#ef4444",
    "#22c55e",
    "#3b82f6",
    "#f59e0b",
    "#a855f7",
    "#06b6d4",
    "#ec4899",
    "#78716c",
)
_ADCS_PANEL_HEIGHT = 132  # px: with the gap, fits a title and 8 series' labels
_ADCS_PANEL_GAP = 12  # px
_ADCS_CHART_HEIGHT = len(_ADCS_PANELS) * (_ADCS_PANEL_HEIGHT + _ADCS_PANEL_GAP)
# The axis tooltip: the beacon's time (each point's third value), then values.
_ADCS_TOOLTIP_JS = (
    "ps => ps.length ? ps[0].value[2] + ' UTC<br>' + ps.map(p => p.marker + "
    "p.seriesName + ': ' + +p.value[1].toFixed(2)).join('<br>') : ''"
)
# Its column (see `mpi_strip.column_positions`) in `_LoadedCollection.adcs`.
_ADCS_X = "_strip_x"


def _adcs_chart_option(adcs: pl.DataFrame, extent: float) -> dict[str, Any]:
    """`adcs` (see `_LoadedCollection.adcs`) as stacked panels whose x axis
    runs 0..`extent` strip columns, edge to edge, so they line up with it.
    """
    grids, x_axes, y_axes, series = [], [], [], []
    for i, (_, columns) in enumerate(_ADCS_PANELS):
        top = i * (_ADCS_PANEL_HEIGHT + _ADCS_PANEL_GAP)
        grids.append({"left": 0, "right": 0, "top": top, "height": _ADCS_PANEL_HEIGHT})
        x_axes.append(
            {
                "type": "value",
                "gridIndex": i,
                "min": 0,
                "max": extent,
                "axisLine": {"show": False},
                "axisTick": {"show": False},
                "axisLabel": {"show": False},
                "splitLine": {"show": False},
            }
        )
        y_axes.append(
            {
                "type": "value",
                "gridIndex": i,
                "scale": True,
                "axisLabel": {"inside": True, "fontSize": 10},
                "splitLine": {"lineStyle": {"opacity": 0.3}},
            }
        )
        for (column, name), color in zip(columns, _ADCS_COLORS, strict=False):
            points = adcs.filter(pl.col(column).is_not_null())
            series.append(
                {
                    "name": name,
                    "type": "line",
                    "xAxisIndex": i,
                    "yAxisIndex": i,
                    "color": color,
                    "symbolSize": 5,
                    "data": [
                        [x, value, _time_text(t)]
                        for x, value, t in points.select(
                            _ADCS_X, column, beacon_data.BEACON_TIME_COLUMN
                        ).iter_rows()
                    ],
                }
            )
    return {
        "animation": False,
        "grid": grids,
        "xAxis": x_axes,
        "yAxis": y_axes,
        "series": series,
        # Confined, as the strip's container would cut off what sticks out.
        "tooltip": {
            "trigger": "axis",
            "confine": True,
            ":formatter": _ADCS_TOOLTIP_JS,
        },
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
    }


_MOMENT_CHART_HEIGHT = 120  # px
# Moment points by signal strength, weakest first: faint grey, so a frame
# with no signal (whose moment is just mid-strip) fades out, to bright red.
# The strength at which points reach the strongest colour, as a percentile of
# the collection's: low, as most frames hold no signal, so the few that do
# stand out rather than only the very strongest of them.
_MOMENT_STRONG_PERCENTILE = 90.0
_MOMENT_COLORS = ("#d1d5db", "#f8c932", "#f98e09", "#b91c1c")


def _moment_chart_option(
    strip: mpi_strip.MpiStrip,
    frames: list[dict[str, Any]],
    mode: mpi_strip.IntensityMode,
    extent: float,
) -> dict[str, Any]:
    """Each of `frames`' signal moment (step 10's, for `mode`) as a scatter
    whose x axis runs 0..`extent` strip columns and y axis over the strip's
    pixels, top to bottom as the strip has them, so it lines up with it --
    each point coloured by its frame's signal strength, from the 1st to the
    `_MOMENT_STRONG_PERCENTILE`th percentile of them.
    """
    moment = mpi_strip.MOMENT_MODE_COLUMNS[mode]
    strength = mpi_strip.STRENGTH_MODE_COLUMNS[mode]
    points = [
        [
            i + 0.5,
            frames[c.frame_index][moment],
            c.frame_counter,
            round(frames[c.frame_index][strength]),
        ]
        for i, c in enumerate(strip.columns)
        if c.frame_index is not None and frames[c.frame_index][moment] is not None
    ]
    strengths = [p[3] for p in points]
    low, high = (
        np.percentile(strengths, (1.0, _MOMENT_STRONG_PERCENTILE))
        if points
        else (0.0, 1.0)
    )
    no_axis = {"show": False}
    return {
        "animation": False,
        "grid": {"left": 0, "right": 0, "top": 4, "bottom": 4},
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": extent,
            "axisLine": no_axis,
            "axisTick": no_axis,
            "axisLabel": no_axis,
            "splitLine": no_axis,
        },
        "yAxis": {
            "type": "value",
            "inverse": True,
            "min": strip.first_pixel_index,
            "max": strip.first_pixel_index + strip.pixel_count - 1,
            "axisLabel": {"inside": True, "fontSize": 10},
            "splitLine": {"lineStyle": {"opacity": 0.3}},
        },
        "series": [
            {
                "type": "scatter",
                "symbolSize": 3,
                "data": points,
            }
        ],
        "visualMap": {
            "show": False,
            "dimension": 3,
            "min": float(low),
            "max": float(max(high, low + 1)),
            "inRange": {"color": list(_MOMENT_COLORS)},
        },
        "tooltip": {
            "trigger": "item",
            ":formatter": (
                "p => 'Frame ' + p.value[2] + ': pixel ' + p.value[1].toFixed(2)"
                " + '<br>Signal ' + p.value[3].toLocaleString() + ' DN'"
            ),
        },
    }


def _adcs_labels(adcs: pl.DataFrame) -> None:
    """The ADCS panels' titles and series colours, beside them."""
    with (
        ui.element("div")
        .classes("relative w-full")
        .style(f"height: {_ADCS_CHART_HEIGHT}px")
    ):
        for i, (title, columns) in enumerate(_ADCS_PANELS):
            top = i * (_ADCS_PANEL_HEIGHT + _ADCS_PANEL_GAP)
            with ui.column().classes("absolute gap-0").style(f"top: {top}px"):
                ui.label(title).classes("text-xs font-bold")
                for (column, name), color in zip(columns, _ADCS_COLORS, strict=False):
                    count = adcs[column].count()
                    ui.label(f"{name}: {plural(count, 'beacon')}").classes(
                        "text-xs"
                    ).style(f"color: {color}")


def _metadata_group(label: str, items: list[tuple[str, Any]]) -> None:
    """One group of the metadata panel, laid out like the MPI Data table's:
    its label as a header over its fields' labels and values.
    """
    with ui.element("div").classes("w-full border rounded"):
        ui.label(label).classes("text-sm font-bold text-center w-full border-b py-1")
        with (
            ui.element("div")
            .classes("grid gap-x-6 gap-y-0 text-xs w-full p-2")
            .style("grid-template-columns: repeat(auto-fill, minmax(24rem, 1fr))")
        ):
            for item_label, value in items:
                with ui.row().classes("no-wrap gap-2 min-w-0"):
                    ui.label(item_label).classes("text-grey flex-none")
                    ui.label(str(value)).classes("font-mono break-all")


def _file_link(row: dict[str, Any]) -> None:
    """A link to the file the collection was recorded to, in the Satellite
    Files page's viewer -- if the MPI analysis named it."""
    # Imported here: `downlinked_files_page` imports this module.
    from .downlinked_files_page import file_page_url  # noqa: PLC0415

    path = row.get("analysis_file") and step_7_pipeline.normalize_path(
        row["analysis_file"]
    )
    if path:
        ui.button(f"View file {path}", icon="description").props(
            f'flat dense no-caps type=a href="{file_page_url(path)}"'
        ).tooltip("Its coverage, downlinks and missing byte ranges")


def _recording_metadata(row: dict[str, Any]) -> None:
    """Every field `mpi_collections.parquet` has on the recording, bar the
    empty ones, grouped and labelled as on the MPI Data page (see
    `mpi_collection_fields`) -- with each group's details there too, and any
    field no group shows at the end.
    """
    cells = fields.collection_cells(row)
    groups = [
        (
            group.label,
            [
                (column.label, cells[column.field])
                for column in (*group.columns, *group.details)
                if cells[column.field] != ""
            ],
        )
        for group in fields.COLUMN_GROUPS
    ]
    other = fields.other_fields(row)
    groups.append(("Other", [(k, fields.cell_text(k, v)) for k, v in other.items()]))
    count = sum(len(items) for _, items in groups)
    with (
        ui.expansion(f"Recording Metadata ({count} fields)", icon="list", value=False)
        .props("dense")
        .classes("w-full border rounded"),
        ui.column().classes("w-full gap-2 p-2"),
    ):
        for label, items in groups:
            if items:
                _metadata_group(label, items)


def _strip_body(  # noqa: PLR0913
    strip: mpi_strip.MpiStrip,
    frames: list[dict[str, Any]],
    mode: mpi_strip.IntensityMode,
    filename: str,
    zoom: int | None,
    adcs: pl.DataFrame,
    on_download: Callable[[], Awaitable[None]],
) -> ui.element:
    """Build the strip, its legends and readout, and under it the signal
    moment chart (for a mode with one) and the ADCS chart, at `zoom` screen pixels per
    column -- the image stretched to that, pixelated -- or fit to the
    width (None); returns the strip's horizontally-scrolling container.
    """
    fit = zoom is None
    # The cleaned signal's moment per frame, for a mode step 10 gives one for
    # (once it's run with them).
    has_moments = (
        mode in mpi_strip.STRENGTH_MODE_COLUMNS
        and bool(frames)
        and mpi_strip.STRENGTH_MODE_COLUMNS[mode] in frames[0]
    )
    with ui.row().classes("w-full items-center gap-6"):
        suffix = " vs median" if mode == _LEVELS_RESTORED_MINUS_MEDIAN else ""
        _legend(
            mpi_strip.INTENSITY_GRADIENT_CSS,
            f"{strip.intensity_low:,.0f} DN{suffix}",
            f"{strip.intensity_high:,.0f} DN{suffix}",
        )
        _legend(mpi_strip.VALUE_GRADIENT_CSS, "Band's lowest", "highest")
        with ui.row().classes("items-center gap-1"):
            ui.element("div").style(
                "background: rgba(128, 128, 128, 0.35); width: 0.75rem; height: 0.75rem"
            )
            ui.label("Frame not received").classes("text-xs")
        ui.button("Download PNG", icon="download", on_click=on_download).props(
            "dense outline"
        )

    with ui.row().classes("w-full no-wrap gap-2 items-start"):
        with (
            ui.column()
            .classes("flex-none gap-0")
            .style(f"width: {_LABEL_COLUMN_WIDTH}")
        ):
            _labels_column(strip)
            ui.element("div").style("height: 1.25rem")  # Beside the time axis.
            if has_moments:
                with (
                    ui.column()
                    .classes("gap-0")
                    .style(f"height: {_MOMENT_CHART_HEIGHT}px")
                ):
                    ui.label("Signal moment (pixel)").classes("text-xs font-bold")
                    ui.label("Proxy for ion arrival angle").classes(
                        "text-xs text-grey"
                    ).tooltip(
                        "The detector pixel the frame's signal centres on: "
                        "where along the strip ions land, which follows the "
                        "angle they arrive at."
                    )
                    ui.label("Coloured by signal strength:").classes("text-xs")
                    _legend(
                        f"linear-gradient(to right, {', '.join(_MOMENT_COLORS)})",
                        "weak",
                        "strong",
                    )
            if not adcs.is_empty():
                _adcs_labels(adcs)
        with (
            ui.element("div")
            .classes(
                f"{_SCROLLER_CLASS} {'overflow-hidden' if fit else 'overflow-x-auto'}"
            )
            .style("flex: 1 1 auto; min-width: 0") as scroller
        ):
            canvas = _strip_canvas(strip, filename, zoom)
            _time_axis(strip, frames, zoom)
            # In strip columns, as shown: a shrunk (fit-width) strip's
            # last image pixel may average past the last column.
            extent = strip.width * strip.bin_columns / strip.zoom
            width = "100%" if fit else f"{len(strip.columns) * zoom}px"
            if has_moments:
                ui.echart(_moment_chart_option(strip, frames, mode, extent)).style(
                    f"width: {width}; height: {_MOMENT_CHART_HEIGHT}px"
                )
            if not adcs.is_empty():
                ui.echart(_adcs_chart_option(adcs, extent)).style(
                    f"width: {width}; height: {_ADCS_CHART_HEIGHT}px"
                )
    if adcs.is_empty():
        ui.label(
            "No ADCS attitude, magnetic field or sun sensor beacons during this "
            "recording."
        ).classes("text-caption text-grey")

    ui.label(
        "Hover over the strip for each frame's values; "
        "click to pin them (to select and copy), click again or Escape to unpin."
    ).classes("text-caption text-grey")
    readout = ui.html("").classes(f"{_READOUT_CLASS} font-mono text-sm")

    def on_mouse(e: GenericEventArguments) -> None:
        lines = _readout_lines(
            strip, frames, mode, e.args["image_x"], e.args["image_y"]
        )
        if lines is None:
            return
        # Straight into the DOM, not `readout.set_content`: any element update
        # makes NiceGUI re-render the whole page's Vue tree, and a burst of
        # them (when the server's busy, e.g. the pipeline's running, and
        # catches up on a backlog of mouse events) ties up the browser's
        # main thread -- freezing the crosshair, which is drawn there.
        content = orjson.dumps(_readout_html(lines)).decode()
        readout.client.run_javascript(
            f"""(() => {{
                const el = getHtmlElement({readout.id});
                if (el && !el.dataset.pinned) el.innerHTML = {content};
            }})()"""
        )

    # Only where the mouse is, in image pixels -- the readout's built here,
    # from data the browser doesn't have.
    canvas.on(
        "mousemove",
        on_mouse,
        throttle=0.05,
        js_handler=f"""(e) => {{
            const r = getHtmlElement({canvas.id}).getBoundingClientRect();
            if (!r.width || !r.height) return;
            // Placed here, not on the server, so it keeps up with the mouse;
            // flipped to the cursor's other side near the window's edges.
            const tip = getHtmlElement({readout.id});
            if (tip && tip.dataset.pinned) return;  // Frozen till unpinned.
            if (tip) {{
                tip.style.display = 'block';
                const gap = 16;
                let x = e.clientX + gap, y = e.clientY + gap;
                if (x + tip.offsetWidth > window.innerWidth) {{
                    x = e.clientX - gap - tip.offsetWidth;
                }}
                if (y + tip.offsetHeight > window.innerHeight) {{
                    y = Math.max(0, e.clientY - gap - tip.offsetHeight);
                }}
                tip.style.left = x + 'px';
                tip.style.top = y + 'px';
            }}
            emit({{
                image_x: (e.clientX - r.left) * {strip.width} / r.width,
                image_y: (e.clientY - r.top) * {strip.height} / r.height,
            }});
        }}""",
    )
    canvas.on(
        "mouseleave",
        js_handler=f"""() => {{
            const tip = getHtmlElement({readout.id});
            if (tip && !tip.dataset.pinned) tip.style.display = 'none';
        }}""",
    )
    # Pin the readout where it is, for copying from; a second click unpins
    # it, and the next mousemove brings it back under the mouse.
    canvas.on(
        "click",
        js_handler=f"""() => {{
            const tip = getHtmlElement({readout.id});
            if (!tip || tip.style.display !== 'block') return;
            if (tip.dataset.pinned) delete tip.dataset.pinned;
            else tip.dataset.pinned = '1';
        }}""",
    )
    return scroller


async def _scroll_center_anchor(scroller: ui.element) -> _ScrollAnchor | None:
    """The part of the strip mid-view in `scroller`, as an anchor to restore
    after a re-render -- or None if unknown (e.g. not mounted, or the
    client's gone) or it doesn't scroll at all (e.g. fit-width), so there's
    no position to keep.

    A fraction of the strip's width rather than a pixel offset, since the
    width changes with the zoom.
    """
    with contextlib.suppress(TimeoutError):
        fraction = await scroller.client.run_javascript(
            f"""(() => {{
                const el = getHtmlElement({scroller.id});
                const img = el && el.querySelector('.{_CANVAS_CLASS}');
                if (!img || !img.clientWidth || el.scrollWidth <= el.clientWidth) {{
                    return null;
                }}
                return (el.scrollLeft + el.clientWidth / 2) / img.clientWidth;
            }})()""",
            timeout=2.0,
        )
        if isinstance(fraction, (int, float)):
            return float(fraction), 0.5
    return None


def _scroll_to_anchor(scroller: ui.element, anchor: _ScrollAnchor) -> None:
    """Scroll `scroller` to `anchor` (see `_ScrollAnchor`), once the browser
    has mounted it (it's usually brand new).
    """
    fraction, viewport = anchor
    # Via the element's client, not `ui.`: works from any task (e.g. a timer).
    scroller.client.run_javascript(
        f"""(() => {{
            const start = performance.now();
            const tick = () => {{
                const el = getHtmlElement({scroller.id});
                const img = el && el.querySelector('.{_CANVAS_CLASS}');
                if (img && img.clientWidth) {{
                    el.scrollLeft =
                        {fraction} * img.clientWidth - {viewport} * el.clientWidth;
                }} else if (performance.now() - start < 2000) {{
                    requestAnimationFrame(tick);
                }}
            }};
            tick();
        }})()"""
    )


def _install_wheel_handler(container: ui.element) -> None:
    """Over the strip (anywhere in `container`): the scroll wheel pans it
    sideways (when it's wider than the view), and Ctrl+scroll dispatches
    `_WHEEL_ZOOM_EVENT` on `container`, its `detail` `{direction, fraction,
    viewport, client_width}` -- `direction` 1 to zoom
    in or -1 to zoom out, at the point under the cursor (as a
    `_ScrollAnchor`) -- instead of zooming the whole page.

    Installed on `container`, which outlives every re-rendered strip.
    Installing it twice on the same element is a no-op.
    """
    container.client.run_javascript(
        f"""(() => {{
            const start = performance.now();
            const install = () => {{
                const root = getHtmlElement({container.id});
                if (!root) {{
                    if (performance.now() - start < 5000) {{
                        requestAnimationFrame(install);
                    }}
                    return;
                }}
                if (root.dataset.wheelInstalled) return;
                root.dataset.wheelInstalled = '1';
                let pending = 0;
                let lastZoomAt = 0;
                root.addEventListener('wheel', (e) => {{
                    const el = e.target.closest('.{_SCROLLER_CLASS}');
                    const img = el && el.querySelector('.{_CANVAS_CLASS}');
                    if (!img || !img.clientWidth) return;
                    const scale = e.deltaMode === 1 ? 16
                        : e.deltaMode === 2 ? el.clientWidth : 1;
                    const dy = e.deltaY * scale;
                    if (e.ctrlKey || e.metaKey) {{
                        // Never the browser's own page zoom, over the strip.
                        e.preventDefault();
                        const now = performance.now();
                        // One step per notch, or per ~0.35 s of trackpad pinch.
                        if (now - lastZoomAt < 350) {{ pending = 0; return; }}
                        pending += dy;
                        if (Math.abs(pending) < 40) return;
                        const x = e.clientX - el.getBoundingClientRect().left;
                        // A DOM event: `container` is a plain element, not
                        // a Vue component with `$emit`.
                        root.dispatchEvent(new CustomEvent('{_WHEEL_ZOOM_EVENT}', {{
                            detail: {{
                            direction: pending < 0 ? 1 : -1,
                            fraction: (el.scrollLeft + x) / img.clientWidth,
                            viewport: x / el.clientWidth,
                            client_width: el.clientWidth,
                        }} }}));
                        pending = 0;
                        lastZoomAt = now;
                    }} else if (
                        Math.abs(dy) > Math.abs(e.deltaX * scale)
                        && el.scrollWidth > el.clientWidth
                    ) {{
                        e.preventDefault();
                        el.scrollLeft += dy;
                    }}
                }}, {{ passive: false }});
            }};
            install();
        }})()"""
    )


def _next_zoom(
    current: int | str, *, direction: int, client_width: float, column_count: int
) -> int | str | None:
    """The `_ZOOMS` level one step in (`direction` > 0) or out from `current`,
    by on-screen pixels per frame -- a fit-width strip's depends on how wide
    it's shown, so it can sit anywhere among the fixed zooms. None at either
    end.
    """
    fit_scale = client_width / max(1, column_count)
    scales = {z: fit_scale if z == _FIT else float(z) for z in _ZOOMS}
    now = scales[current]
    if direction > 0:
        bigger = [z for z in _ZOOMS if scales[z] > now]
        return min(bigger, key=lambda z: scales[z]) if bigger else None
    smaller = [z for z in _ZOOMS if scales[z] < now]
    return max(smaller, key=lambda z: scales[z]) if smaller else None


def _paragraph(text: str) -> None:
    """`text` as a paragraph -- markdown, for filenames in backticks."""
    ui.markdown(text).classes("text-sm")


def _step_cards(steps: tuple[tuple[str, str], ...]) -> None:
    with ui.grid(columns="repeat(auto-fit, minmax(16rem, 1fr))").classes(
        "w-full gap-2"
    ):
        for number, (name, text) in enumerate(steps, start=1):
            with ui.card().props("flat bordered").classes("gap-1 p-3"):
                ui.label(f"Step {number}").classes(
                    "text-caption text-grey text-uppercase"
                )
                ui.label(name).classes("text-sm font-bold")
                _paragraph(text)


def _explanation(intro: str, steps: tuple[tuple[str, str], ...], limits: str) -> None:
    """A method's explanation: what it gives, its steps, and its limits."""
    with ui.column().classes("w-full gap-3 p-2"):
        _paragraph(intro)
        _step_cards(steps)
        ui.label("Limits").classes("text-sm font-bold")
        _paragraph(limits)


def _local_background_explanation() -> None:
    _explanation(
        f"{_LOCAL_BACKGROUND_NAME} is simple_sat_ops' MPI viewer cleaning. Its "
        'steps are cumulative: "Steps 1-2" is step 1, then step 2.',
        _LOCAL_BACKGROUND_STEP_TEXTS,
        "A frame with no value at a step is blank: e.g. no 0 V frame nearby "
        "for step 3, or its previous frame missing, which places a frame in "
        "its sweep.",
    )


def _levels_restored_explanation() -> None:
    _explanation(
        f"{_LEVELS_RESTORED_NAME} is raw counts with only the instrument's "
        "re-zeroing undone: noise, fixed pattern, drift and any ion signal "
        "are kept.",
        _LEVELS_RESTORED_STEP_TEXTS,
        "A real change in the signal right at a background frame is removed "
        "along with the step. A recording with no background frame is blank.",
    )


def _night_reference_explanation() -> None:
    _explanation(
        f"{_NIGHT_REFERENCE_NAME} subtracts a background measured in the "
        "dark, refitted from the dark recordings in the data each time "
        "pipeline step 10 runs. Without them, it's blank. "
        f"{_FIXED_CALIBRATION_NAME} uses a stored copy instead.",
        _NIGHT_REFERENCE_STEP_TEXTS,
        _DARK_BACKGROUND_LIMITS_TEXT,
    )


def _fixed_calibration_explanation() -> None:
    _explanation(
        f"{_FIXED_CALIBRATION_NAME} subtracts a background measured in the "
        "dark and stored in `fixed_calibration.json`, using no other recording. "
        f"It matches {_NIGHT_REFERENCE_NAME} while the same dark recordings "
        "are in the data.",
        _FIXED_CALIBRATION_STEP_TEXTS,
        f"{_DARK_BACKGROUND_LIMITS_TEXT} The stored background is refitted by "
        "hand (see step 10's `fixed_calibration.py`).",
    )


def _valid_settings(saved: Any) -> dict[str, Any]:
    """`saved` (as stored under `_SETTINGS_STORAGE_KEY`, from any earlier
    version of this page -- or anything else) with each setting that isn't
    one of its control's options back at its default.
    """
    saved = saved if isinstance(saved, dict) else {}
    return {
        name: saved[name] if saved.get(name) in options else _DEFAULT_SETTINGS[name]
        for name, options in _SETTING_OPTIONS.items()
    }


def _mode_for(settings: dict[str, Any]) -> mpi_strip.IntensityMode:
    """What the strip's colours show, for `_valid_settings`' `settings`."""
    if settings["values"] == _CLEANED:
        method = settings["method"]
        return settings["clean_step"] if method == _LOCAL_BACKGROUND else method
    if settings["values"] == "raw":
        return "raw"
    return _LEVELS_RESTORED_BY_BASELINE[settings["baseline"]]


# What the strip shows until a viewer picks otherwise.
DEFAULT_INTENSITY_MODE = _mode_for(_DEFAULT_SETTINGS)


class _ValueControls:
    """The controls picking what the strip's colours show, and their scale:
    only those that apply to the values picked are shown. Each change is
    remembered per browser (see `_SETTINGS_STORAGE_KEY`), and the next
    recording, or visit, starts from it.
    """

    def __init__(self) -> None:
        self._settings = _valid_settings(app.storage.user.get(_SETTINGS_STORAGE_KEY))
        self._toggles: dict[str, ui.toggle] = {}
        self._boxes: dict[str, ui.column] = {}
        for name, label in (
            ("values", "Values"),
            ("baseline", "Per-Pixel Baseline"),
            ("method", "Cleaning Method"),
            ("clean_step", "Cleaning Steps Applied"),
            ("range", "Value Scale"),
        ):
            with _labelled(label) as box:
                toggle = ui.toggle(
                    _SETTING_OPTIONS[name], value=self._settings[name]
                ).props("dense no-caps")
                toggle.classes(_TOGGLE_CLASS)
                toggle.on_value_change(lambda e, n=name: self._on_change(n, e.value))
            self._toggles[name] = toggle
            self._boxes[name] = box
        self._explanations: dict[str, ui.column] = {}
        self._listeners: list[Callable[[], Awaitable[None]]] = []
        self._sync_visibility()

    @property
    def mode(self) -> mpi_strip.IntensityMode:
        return _mode_for(self._settings)

    @property
    def intensity_range(self) -> mpi_strip.IntensityRange:
        return self._settings["range"]

    def on_change(self, listener: Callable[[], Awaitable[None]]) -> None:
        """Call `listener` when what the strip shows (its mode or scale)
        changes -- not for a choice that's hidden, so changes nothing.
        """
        self._listeners.append(listener)

    def add_explanations(self) -> None:
        """Add how each kind of values is made, as expansions, shown only
        while those values are.
        """
        for key, title, explain, warning in (
            (
                _LOCAL_BACKGROUND,
                "How local background cleaning works",
                _local_background_explanation,
                _DOME_SWEEP_WARNING,
            ),
            (
                _NIGHT_REFERENCE,
                "How night reference cleaning works",
                _night_reference_explanation,
                None,
            ),
            (
                _FIXED_CALIBRATION,
                "How fixed calibration cleaning works",
                _fixed_calibration_explanation,
                None,
            ),
            (
                "levels_restored",
                "How level restoring works",
                _levels_restored_explanation,
                None,
            ),
        ):
            with ui.column().classes("w-full gap-1") as shown_with:
                if warning is not None:
                    with ui.row().classes("items-center gap-1 no-wrap"):
                        ui.icon("warning", color="warning")
                        ui.label(warning).classes("text-caption")
                with (
                    ui.expansion(title, icon="info", value=False)
                    .props("dense")
                    .classes("w-full border rounded")
                ):
                    explain()
            self._explanations[key] = shown_with
        self._sync_visibility()

    async def _on_change(self, name: str, value: Any) -> None:
        before = (self.mode, self.intensity_range)
        self._settings[name] = value
        app.storage.user[_SETTINGS_STORAGE_KEY] = dict(self._settings)
        self._sync_visibility()
        if (self.mode, self.intensity_range) != before:
            for listener in self._listeners:
                await listener()

    def _sync_visibility(self) -> None:
        values = self._settings["values"]
        cleaned = values == _CLEANED
        method = self._settings["method"]
        self._boxes["baseline"].set_visibility(values == "levels_restored")
        self._boxes["method"].set_visibility(cleaned)
        self._boxes["clean_step"].set_visibility(
            cleaned and method == _LOCAL_BACKGROUND
        )
        shown = method if cleaned else values
        for key, explanation in self._explanations.items():
            explanation.set_visibility(key == shown)


def _labelled(label: str) -> ui.column:
    """A column with a small caption `label`, for a control placed in it."""
    with ui.column().classes("gap-0") as column:
        ui.label(label).classes("text-caption text-grey")
    return column


def _summary_text(frames: pl.DataFrame) -> str:
    recordings = frames["collection_started_at"].n_unique()
    first, last = frames["collected_at"].min(), frames["collected_at"].max()
    parts = [f"{first:%Y-%m-%d} {_time_text(first)} to {_time_text(last)} UTC"]
    if recordings > 1:
        parts.append(f"{recordings} recordings, each starting its counter at 0")
    return " · ".join(parts)


# The page URL's query parameter naming the collection being viewed.
COLLECTION_QUERY_PARAM = "collection"
MPI_VIS_PATH = "/mpi-vis"
# Dispatched on the page's URL-sync element when the browser's back/forward
# buttons change the URL -- see `_MpiStripView`.
_URL_CHANGE_EVENT = "strip_url_change"
# The page fills the window under the header (57px) and within NiceGUI's page
# padding (2rem), so the collections list and the strip scroll separately.
_PAGE_HEIGHT = "calc(100vh - 57px - 2rem)"


def collection_key(started_at: datetime) -> str:
    """`started_at` (a collection's `collection_started_at`) as it appears in
    the URL, e.g. "2026-10-30T20:17:01.123Z" -- unique per collection.
    """
    return f"{started_at:%Y-%m-%dT%H:%M:%S}.{started_at.microsecond // 1000:03d}Z"


def vis_page_url(key: str) -> str:
    """The MPI Vis page open at the collection `key` (see `collection_key`)."""
    return f"{MPI_VIS_PATH}?{COLLECTION_QUERY_PARAM}={quote(key, safe='')}"


def _collection_item_caption(row: dict[str, Any]) -> str:
    present, expected = row.get("frames_present") or 0, row.get("frames_expected")
    return f"{present:,} of {expected:,} frames" if expected else f"{present:,} frames"


@dataclass(frozen=True, slots=True)
class _LoadedCollection:
    """A collection's frames, loaded and decoded -- everything the strip
    needs that doesn't depend on the view's settings.
    """

    prepared: mpi_strip.PreparedFrames
    # Each frame's fields bar its pixels, for the readout and time axis.
    frame_rows: list[dict[str, Any]]
    summary: str
    # The extended beacons' attitude estimate, magnetic field and sun sensors
    # over the frames' times, each with its place along the strip (`_ADCS_X`).
    adcs: pl.DataFrame


def _load_collection(
    data_dir: Path, row: dict[str, Any], collections: pl.DataFrame
) -> _LoadedCollection | None:
    """Blocking -- run it via `run.io_bound`. None when none of the
    collection's frames have been downlinked.
    """
    frames = mpi_strip.load_collection_frames(data_dir, row, collections)
    prepared = mpi_strip.prepare_frames(frames)
    if prepared is None:
        return None
    frame_times = frames["collected_at"]
    adcs = beacon_data.load_adcs_between(
        data_dir / step_5_pipeline.OUTPUT_FILENAME,
        frame_times.min(),  # pyright: ignore[reportArgumentType]
        frame_times.max(),  # pyright: ignore[reportArgumentType]
    )
    adcs = adcs.with_columns(
        pl.Series(
            _ADCS_X,
            mpi_strip.column_positions(
                prepared.columns,
                frame_times.to_list(),
                adcs[beacon_data.BEACON_TIME_COLUMN].to_list(),
            ),
        )
    ).filter(pl.col(_ADCS_X).is_not_nan())
    return _LoadedCollection(
        prepared=prepared,
        frame_rows=frames.drop("pixels").to_dicts(),
        summary=_summary_text(frames),
        adcs=adcs,
    )


class _MpiStripView:
    """The page's collections list and strip view. `set_collections` (once
    loaded) gives it the collections to list and look keys up in; `show`
    switches it to one.
    """

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._collections: pl.DataFrame | None = None
        self._rows_by_key: dict[str, dict[str, Any]] = {}
        self._items: dict[str, ui.item] = {}
        self._active_key: str | None = None
        # Bumped per `show`, so a slow load for a collection the user has
        # since moved on from is dropped instead of displayed.
        self._load_generation = 0

        # Listens for back/forward; registered now, before it reaches the
        # browser.
        url_sync = ui.element("div").classes("hidden")
        url_sync.on(
            _URL_CHANGE_EVENT,
            lambda e: self._on_url_change(e.args["detail"]),
            ["detail"],
        )
        ui.add_body_html(
            f"""<script>
            window.addEventListener('popstate', () => {{
                const el = getHtmlElement({url_sync.id});
                if (el) el.dispatchEvent(new CustomEvent('{_URL_CHANGE_EVENT}', {{
                    detail: new URL(location.href).searchParams.get(
                        '{COLLECTION_QUERY_PARAM}') || ''
                }}));
            }});
            </script>"""
        )

        with ui.row().classes("w-full items-center gap-x-4 gap-y-0"):
            # As wide as the list below, so the title starts above the strip.
            ui.label("MPI Vis").classes("text-2xl font-bold w-64")
            self._title = ui.label().classes("text-lg font-bold")
            self._summary = ui.label().classes("text-caption text-grey")
            self._file = ui.row()
        with ui.row().classes("w-full no-wrap gap-4 grow min-h-0"):
            with ui.column().classes(
                "w-64 flex-none h-full overflow-y-auto gap-0 border-r pr-2"
            ):
                ui.label("MPI Collections").classes("text-caption text-grey")
                self._list = ui.list().props("dense separator").classes("w-full")
                with self._list, ui.row().classes("items-center gap-2 p-2"):
                    ui.spinner(size="sm")
                    ui.label("Loading...").classes("text-grey")
            with ui.column().classes("grow min-w-0 h-full overflow-y-auto gap-2"):
                with ui.row().classes("items-end gap-4 flex-wrap"):
                    with _labelled("Time Scale"):
                        zoom_toggle = ui.toggle(_ZOOMS, value=_DEFAULT_ZOOM)
                    zoom_toggle.props("dense no-caps").classes(_TOGGLE_CLASS)
                    controls = _ValueControls()
                with ui.element("div").classes(
                    "w-full grid grid-cols-1 xl:grid-cols-2 gap-2 items-start"
                ):
                    with ui.column().classes("gap-0 min-w-0"):
                        controls.add_explanations()
                    self._metadata = ui.column().classes("gap-0 min-w-0")
                self._body = ui.column().classes("w-full gap-2")
        self._viewer = _StripViewer(
            body=self._body,
            zoom_toggle=zoom_toggle,
            controls=controls,
        )
        _install_wheel_handler(self._body)

    def set_collections(self, collections: pl.DataFrame) -> None:
        """(Re)list `collections` (`mpi_collections.parquet`), newest first."""
        self._collections = collections
        rows = collections.sort("collection_started_at", descending=True).to_dicts()
        self._rows_by_key = {
            collection_key(r["collection_started_at"]): r for r in rows
        }
        self._items = {}
        self._list.clear()
        with self._list:
            if not rows:
                ui.markdown(
                    "No MPI collections yet -- run the pipeline (`step_1` to "
                    "`step_3`, then `step_9` through `step_10`) first."
                ).classes("text-caption text-grey p-2")
            for key, row in self._rows_by_key.items():
                # NiceGUI passes the click event first; the key's bound after.
                with (
                    ui.item(on_click=lambda _e, k=key: self.show(k)) as item,
                    ui.item_section(),
                ):
                    ui.item_label(
                        f"{row['collection_started_at']:%Y-%m-%d %H:%M:%S} UTC"
                    )
                    ui.item_label(_collection_item_caption(row)).props("caption")
                if not row.get("frames_present"):
                    item.props("disable")
                self._items[key] = item
        self._highlight(self._active_key)

    def notify_missing(self, key: str) -> None:
        with self._body:  # A UI context, even when called from a timer.
            ui.notify(f"No MPI collection starting at {key}.", type="warning")

    def has_collection(self, key: str) -> bool:
        return key in self._rows_by_key

    def newest_with_frames(self) -> str | None:
        return next(
            (k for k, r in self._rows_by_key.items() if r.get("frames_present")), None
        )

    async def show(self, key: str, *, url: str | None = "push") -> None:
        """Switch to the collection `key` (see `collection_key`), and set the
        URL to it: `url` "push" as a new history entry, "replace" in place
        of the current one, or None not at all (e.g. when the URL's what
        asked for it).
        """
        row = self._rows_by_key.get(key)
        if row is None or self._collections is None:
            self.notify_missing(key)
            return
        self._active_key = key
        self._highlight(key)
        if url is not None:
            _set_url_collection(self._body, key, replace=url == "replace")

        self._load_generation += 1
        generation = self._load_generation
        started_at = row["collection_started_at"]
        self._title.set_text(
            f"MPI Collection Started {started_at:%Y-%m-%d %H:%M:%S} UTC"
        )
        self._summary.set_text("")
        self._file.clear()
        with self._file:
            _file_link(row)
        self._metadata.clear()
        with self._metadata:
            _recording_metadata(row)
        self._viewer.clear_strip()
        with self._body, ui.row().classes("items-center gap-2 p-2"):
            ui.spinner(size="md")
            ui.label("Loading frames...").classes("text-grey")

        loaded = await run.io_bound(
            _load_collection, self._data_dir, row, self._collections
        )
        if generation != self._load_generation:
            return  # Another collection's been picked meanwhile.
        if loaded is None:
            self._body.clear()
            with self._body:
                ui.label("No frames of this collection have been downlinked.").classes(
                    "text-grey"
                )
            return
        self._summary.set_text(loaded.summary)
        await self._viewer.show(
            loaded, filename=f"mpi_collection_{started_at:%Y-%m-%d_%H%M%S}Z.png"
        )

    def _highlight(self, key: str | None) -> None:
        for item_key, item in self._items.items():
            if item_key == key:
                item.props("active")
                item.client.run_javascript(
                    f"getHtmlElement({item.id})?.scrollIntoView({{block: 'nearest'}})"
                )
            else:
                item.props(remove="active")

    async def _on_url_change(self, key: str) -> None:
        """The browser's back/forward buttons moved to a URL viewing `key`
        (a `collection_key`), or none (`""`) -- the newest collection, then.
        """
        if not key:
            newest = self.newest_with_frames()
            if newest is not None and newest != self._active_key:
                await self.show(newest, url="replace")
        elif key != self._active_key:
            await self.show(key, url=None)


def _set_url_collection(element: ui.element, key: str, *, replace: bool) -> None:
    """Set the page URL's `COLLECTION_QUERY_PARAM` to `key`, as a new history
    entry (or, if `replace`, in place of the current one) -- unless it's
    already that. `element` is any element on the page, for its client.
    """
    method = "replaceState" if replace else "pushState"
    element.client.run_javascript(
        f"""(() => {{
            const url = new URL(location.href);
            const key = {orjson.dumps(key).decode()};
            if (url.searchParams.get('{COLLECTION_QUERY_PARAM}') === key) return;
            url.searchParams.set('{COLLECTION_QUERY_PARAM}', key);
            history.{method}(null, '', url);
        }})()"""
    )


# The strip images kept per collection: one per (value processing, value
# scale, fit-width or not) -- every fixed zoom shares one image, stretched.
_StripKey = tuple[str, str, bool]


class _StripViewer:
    """Renders a collection's strip into `body` per the toggles' settings,
    re-rendering when they change, and handles the wheel over it (see
    `_install_wheel_handler`). `show` switches it to another collection.
    """

    def __init__(
        self,
        *,
        body: ui.element,
        zoom_toggle: ui.toggle,
        controls: _ValueControls,
    ) -> None:
        self._body = body
        self._zoom_toggle = zoom_toggle
        self._controls = controls
        self._loaded: _LoadedCollection | None = None
        self._strips: dict[_StripKey, mpi_strip.MpiStrip] = {}
        self._filename = ""
        self._column_count = 0
        self._fit_zoom = 1
        self._scroller: ui.element | None = None
        # Set by a Ctrl+scroll zoom, for the render it triggers to scroll to.
        self._pending_anchor: _ScrollAnchor | None = None
        self._rendering = False

        zoom_toggle.on_value_change(self.render)
        controls.on_change(self.render)
        # Registered now, before `body` reaches the browser: a listener added
        # to an element it already has isn't reliably wired up there.
        body.on(
            _WHEEL_ZOOM_EVENT,
            lambda e: self._on_wheel_zoom(e.args["detail"]),
            ["detail"],
        )

    def clear_strip(self) -> None:
        """Drop the current collection (e.g. while the next one loads)."""
        self._loaded = None
        self._strips = {}
        self._scroller = None
        self._body.clear()

    async def show(self, loaded: _LoadedCollection, *, filename: str) -> None:
        """Switch to (and render) a collection, keeping the current view
        settings; it starts scrolled to the start.
        """
        self._loaded = loaded
        self._strips = {}
        self._filename = filename
        self._column_count = len(loaded.prepared.columns)
        self._fit_zoom = max(
            1, math.ceil(_FIT_RENDER_WIDTH_PX / max(1, self._column_count))
        )
        self._scroller = None
        self._pending_anchor = None
        await self.render()

    async def render(self) -> None:
        if self._loaded is None:
            return
        self._rendering = True
        try:
            await self._render(self._loaded)
        finally:
            self._rendering = False

    async def _render(self, loaded: _LoadedCollection) -> None:
        mode = self._controls.mode
        zoom = None if self._zoom_toggle.value == _FIT else self._zoom_toggle.value
        intensity_range = self._controls.intensity_range
        key = (mode, intensity_range, zoom is None)
        strip = self._strips.get(key)
        if strip is None:
            strip = await run.io_bound(
                mpi_strip.render_prepared,
                loaded.prepared,
                zoom=self._fit_zoom if zoom is None else 1,
                mode=mode,
                intensity_range=intensity_range,
                # Fit-width: no wider than it's worth sending, as the browser
                # would only shrink it.
                max_width=_FIT_RENDER_WIDTH_PX if zoom is None else None,
                tile_width=mpi_strip.TILE_WIDTH,
            )
            if strip is None or loaded is not self._loaded:
                return  # Server shutting down, or switched collections meanwhile.
            self._strips[key] = strip
        # A Ctrl+scroll zoom keeps the point under the cursor in place;
        # anything else keeps whatever's mid-view there. Read just before
        # swapping strips, so scrolling done while this one rendered isn't lost.
        anchor, self._pending_anchor = self._pending_anchor, None
        if anchor is None and self._scroller is not None:
            anchor = await _scroll_center_anchor(self._scroller)
            if loaded is not self._loaded:
                return
        self._body.clear()
        with self._body:
            if (
                mode in mpi_strip.CLEANED_MODE_COLUMNS
                or mode == _LEVELS_RESTORED_MINUS_MEDIAN
            ) and not strip.has_pixel_values:
                ui.markdown(
                    "No values for this collection -- "
                    f"{_NEEDS.get(mode, '')}run pipeline step 10 "
                    "(`cts1_processing_pipeline step_10`)."
                ).classes("text-caption text-warning")
            self._scroller = _strip_body(
                strip,
                loaded.frame_rows,
                mode,
                self._filename,
                zoom,
                loaded.adcs,
                on_download=lambda: self._download(loaded, mode, intensity_range),
            )
        if anchor is not None:
            _scroll_to_anchor(self._scroller, anchor)

    async def _download(
        self,
        loaded: _LoadedCollection,
        mode: mpi_strip.IntensityMode,
        intensity_range: mpi_strip.IntensityRange,
    ) -> None:
        """Download the strip as one PNG, 1 image pixel per column -- only
        rendered when asked for, as the page itself shows it in tiles.
        """
        strip = await run.io_bound(
            mpi_strip.render_prepared,
            loaded.prepared,
            mode=mode,
            intensity_range=intensity_range,
        )
        if strip is not None:
            with self._body:  # A UI context, for the client to download on.
                ui.download.content(strip.png, self._filename, "image/png")

    def _on_wheel_zoom(self, detail: dict[str, Any]) -> None:
        """Step the zoom in/out at the cursor -- `detail` as dispatched by
        `_install_wheel_handler`.
        """
        if self._rendering or self._loaded is None:
            return  # Don't stack up slow renders from one long gesture.
        target = _next_zoom(
            self._zoom_toggle.value,
            direction=detail["direction"],
            client_width=detail["client_width"],
            column_count=self._column_count,
        )
        if target is None:
            return
        self._pending_anchor = (detail["fraction"], detail["viewport"])
        self._zoom_toggle.value = target  # Re-renders, via `on_value_change`.


def build_mpi_vis_page(data_dir: Path, *, collection: str | None = None) -> None:
    """`collection`: a `collection_key` to open at, from the URL -- else the
    newest collection with any frames downlinked.
    """
    ui.add_css(_TOGGLE_CSS)
    # Escape unpins the hover readout (see `_strip_body`); once per page, by
    # class, so it outlives the strip's re-renders.
    ui.add_head_html(f"""<script>
        document.addEventListener('keydown', (e) => {{
            if (e.key !== 'Escape') return;
            for (const tip of document.querySelectorAll(
                '.{_READOUT_CLASS}[data-pinned]'
            )) {{
                delete tip.dataset.pinned;
                tip.style.display = 'none';
            }}
        }});
    </script>""")
    with (
        page_shell()
        .classes(remove="p-4 gap-4", add="px-4 gap-2")
        .style(f"height: {_PAGE_HEIGHT}")
    ):
        view = _MpiStripView(data_dir)

    async def _load() -> None:
        collections = await run.io_bound(mpi_collections.load_collections, data_dir)
        if collections is None:
            return  # Server shutting down.
        view.set_collections(collections)
        if collection and view.has_collection(collection):
            await view.show(collection, url=None)  # The URL already names it.
            return
        if collection:
            view.notify_missing(collection)
        newest = view.newest_with_frames()
        if newest is not None:
            await view.show(newest, url="replace")

    ui.timer(0, _load, once=True)
