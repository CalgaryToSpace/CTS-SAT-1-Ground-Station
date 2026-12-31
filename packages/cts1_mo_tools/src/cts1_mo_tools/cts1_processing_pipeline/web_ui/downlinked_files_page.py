"""The "Satellite Files" page: one table of every file known to be on the
satellite or reassembled from bulk downlinks (`downlinked_files`),
and -- with `?file=<file key>` -- one reassembled file's viewer: its
image/text/hex preview, byte coverage map, and every downlink of it. Plus
the "Image Gallery" page, of the images among them. See `downlinked_files`
for the data layer.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = [
    "IMAGE_GALLERY_PATH",
    "SATELLITE_FILES_PATH",
    "build_image_gallery_page",
    "build_satellite_files_page",
    "file_page_url",
    "time_range",
    "time_range_inputs",
]

import inspect
import math
from dataclasses import dataclass
from pathlib import Path  # noqa: TC003 -- tyro needs this at runtime elsewhere
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlparse

import orjson
from nicegui import run, ui

from cts1_mo_tools import adcs_pointing as pointing
from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.file_reassembly import (
    ByteStatus,
    checksum_matches,
)
from cts1_mo_tools.plural import plural
from cts1_mo_tools.time_str import duration_str

from . import countries, downlinked_files, image_map, mpi_collections
from .export_page import RANGE_INPUT_MASK, RANGE_INPUT_PLACEHOLDER, _parse_range_input
from .file_reassembler_page import coverage_map
from .layout import page_shell, search_by_words
from .mpi_strip_view import collection_key, vis_page_url
from .pretty_json import pretty_json
from .preview_image_route import preview_image_url

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    import polars as pl
    from nicegui.events import ValueChangeEventArguments

SATELLITE_FILES_PATH = "/satellite-files"
IMAGE_GALLERY_PATH = "/image-gallery"
GLOBE_VIEWER_URL = "https://jonathe0.github.io/Sat-1-Photos/globe/"

# How much of a file the viewer shows as text or hex.
TEXT_PREVIEW_BYTES = 64 * 1024
HEX_PREVIEW_BYTES = 4 * 1024
HEX_BYTES_PER_LINE = 16

# Rendering a coverage map is one pixel per byte; past this it's more
# scrolling than information.
MAX_COVERAGE_MAP_BYTES = 4 * 1024 * 1024

# The bulk downlink's throughput, for estimating each range's re-downlink time.
DOWNLINK_BYTES_PER_SEC = 780
DEFAULT_JOIN_BELOW_KIB = 16

TABLE_ROWS_PER_PAGE = 50
GALLERY_THUMBNAIL_HEIGHT_PX = 160
# Tiles shown at first and added per "Load more", so a page load stays well
# under the previews' rate limit.
GALLERY_PAGE_SIZE = 50
# Least time between loads triggered by scrolling: `GALLERY_PAGE_SIZE` images per
# this long is the 10 requests/s that `nginx/nginx.conf` allows.
GALLERY_AUTO_LOAD_INTERVAL_SEC = 5.0
# Kp badge colour by whole Kp, 0-9: greens while quiet, through amber
# (active, 4), into orange-red at storm levels (NOAA G1-G5 at 5-9).
_KP_COLORS = (
    "green-9",
    "green-7",
    "light-green-8",
    "lime-9",
    "amber-9",
    "orange-9",
    "deep-orange-9",
    "red-9",
    "pink-10",
    "purple-10",
)

_STATUS_COLORS = {
    "Verified": "positive",
    "Complete, partly verified": "positive",
    "Complete, SHA-256 missing": "warning",
    "SHA-256 mismatch": "negative",
    "Conflicting": "warning",
    "Partial": "grey",
    "Not downlinked": "grey",
}

_LISTING_STATUS_TEXT = {
    "listed": "Listed",
    "not_in_latest_listing": "Gone from latest listing",
    "newer_than_latest_listing": "Newer than latest listing",
    "never_listed": "Never listed",
}

# How each chunk was tied to its file -- see `step_8_reassemble_downlinked_files`.
_ATTRIBUTION_TEXT = {
    "header": "header",
    "beacon": "beacon",
    "next_beacon": "next beacon",
    "time_window": "nearby (filled a gap)",
    "unattributed": "unattributed",
    "ambiguous": "ambiguous (discarded)",
    "ambiguous_verified": "ambiguous (kept: SHA-256 verified)",
}

_SOURCE_TEXT = {
    "listing": "listing",
    "bulk_downlink_header": "downlink header",
    "adcs_file_header": "ADCS file header",
    "file_map": "file map",
    "mpi_analysis": "MPI analysis",
    "other": "other",
}


def file_page_url(file_key: str) -> str:
    """The viewer for one reassembled file."""
    return f"{SATELLITE_FILES_PATH}?{urlencode({'file': file_key})}"


def _when(value: datetime | None) -> str:
    return "" if value is None else f"{value:%Y-%m-%d %H:%M:%S}"


def _kp(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def kp_color(kp: float) -> str:
    """`_KP_COLORS`' colour for `kp`, rounded: "5-" (4.67) is storm level, as
    NOAA counts it."""
    return _KP_COLORS[min(max(round(kp), 0), len(_KP_COLORS) - 1)]


def _size(value: int | None) -> str:
    return "" if value is None else f"{value:,} B"


def _json_list_text(value: str | None, names: dict[str, str] | None = None) -> str:
    items = [str(item) for item in (orjson.loads(value) if value else [])]
    return ", ".join((names or {}).get(item, item) for item in items)


def _loading() -> None:
    with ui.row().classes("items-center gap-2 p-2"):
        ui.spinner(size="md")
        ui.label("Loading...").classes("text-grey")


def _not_run_yet(step: str) -> None:
    ui.label(f"Nothing yet -- run the pipeline (through {step}) first.").classes(
        "text-caption text-grey mt-2"
    )


def _search_input(table: ui.table, placeholder: str, columns: tuple[str, ...]) -> None:
    ui.input(placeholder=placeholder).props("dense clearable outlined").classes(
        "w-80"
    ).bind_value_to(table, "filter")
    search_by_words(table, columns)


def _link_cell_slot(href_field: str, icon: str, tooltip: str) -> str:
    return (
        f'<q-td :props="props" auto-width><q-btn v-if="props.row.{href_field}" '
        f'flat round dense size="sm" icon="{icon}" type="a" '
        f':href="props.row.{href_field}"><q-tooltip>{tooltip}</q-tooltip>'
        "</q-btn></q-td>"
    )


def _status_cell_slot() -> str:
    colors = ", ".join(f"'{k}': '{v}'" for k, v in _STATUS_COLORS.items())
    return (
        f'<q-td :props="props"><q-badge v-if="props.value" '
        f":color=\"({{{colors}}})[props.value] || 'grey'\" "
        ':label="props.value" /></q-td>'
    )


# -- Gallery -------------------------------------------------------------------


def time_range_inputs(on_change: Callable[[], Any]) -> tuple[ui.input, ui.input]:
    """Start and End (UTC) inputs for when images were captured, calling
    `on_change` once a value is complete (or cleared: open-ended)."""

    async def _changed(value: str | None) -> None:
        if not value or _parse_range_input(value) is not None:
            result = on_change()
            if inspect.isawaitable(result):
                await result

    start, end = (
        ui.input(
            label,
            placeholder=RANGE_INPUT_PLACEHOLDER,
            on_change=lambda e: _changed(e.value),
        )
        .props(f'mask="{RANGE_INPUT_MASK}" dense clearable debounce=600')
        .classes("w-48")
        .tooltip("When captured, in UTC. Leave empty for no limit.")
        for label in ("Captured from (UTC)", "Captured to (UTC)")
    )
    return start, end


def time_range(start: ui.input, end: ui.input) -> dict[str, datetime | None]:
    """`filter_gallery_images`' `start` and `end` from `time_range_inputs`."""
    return {
        "start": _parse_range_input(start.value),
        "end": _parse_range_input(end.value),
    }


_ENHANCE_TOOLTIP = (
    "Stretch the brightness hard, to see aurora and city lights in night photos."
)


def _gallery_card(  # noqa: PLR0913 -- one per gallery control
    images: pl.DataFrame | None,
    order: str,
    *,
    descending: bool,
    lighting: str,
    complete_only: bool,
    enhance: bool,
    captured: dict[str, datetime | None],
) -> None:
    limit = GALLERY_PAGE_SIZE
    with ui.card().classes("w-full"):
        if images is None:
            _loading()
            return
        if images.is_empty():
            _not_run_yet("step_8")
            return

        shown = downlinked_files.filter_gallery_images(
            images, lighting, complete_only=complete_only, **captured
        )
        rows = downlinked_files.sort_gallery_images(shown, order, descending=descending)
        grid = ui.element("div").classes(
            "w-full grid gap-3 grid-cols-[repeat(auto-fill,minmax(180px,1fr))]"
        )

        def _add_tiles(start: int, count: int) -> None:
            with grid:
                for row in rows.slice(start, count).to_dicts():
                    _gallery_tile(
                        row,
                        enhance=enhance,
                        show_kp=lighting == "Night" or order == "Kp",
                    )

        # Appends, so the tiles already there aren't redrawn.
        def _load_more(count: int) -> None:
            nonlocal limit
            _add_tiles(limit, count)
            limit += count
            footer.refresh()

        def _add_scroll_trigger() -> None:
            # Fires while still a bit below the screen, to load ahead.
            ui.element("q-intersection").props('margin="0px 0px 600px 0px"').classes(
                "w-px h-px"
            ).mark("gallery-scroll-trigger").on(
                "visibility",
                lambda e: _load_more(GALLERY_PAGE_SIZE) if e.args else None,
            )

        # Each refresh makes a new scroll trigger, which fires again if it's
        # still on screen (e.g. the images don't fill it yet).
        @ui.refreshable
        def footer() -> None:
            with ui.row().classes("w-full items-center justify-between"):
                ui.label(
                    f"Showing {min(limit, len(shown)):,} of {len(shown):,} matching "
                    f"({plural(len(images), 'image')} in all)."
                ).classes("text-caption text-grey")
                if (remaining := len(shown) - limit) > 0:
                    with ui.row().classes("gap-2"):
                        ui.timer(
                            GALLERY_AUTO_LOAD_INTERVAL_SEC,
                            _add_scroll_trigger,
                            once=True,
                        )
                        ui.button(
                            f"Load {min(GALLERY_PAGE_SIZE, remaining)} more",
                            icon="expand_more",
                            on_click=lambda: _load_more(GALLERY_PAGE_SIZE),
                        ).props("flat")
                        if remaining > GALLERY_PAGE_SIZE:
                            # Images still load lazily, as they're scrolled to.
                            ui.button(
                                f"Load all {remaining} more",
                                icon="unfold_more",
                                on_click=lambda: _load_more(remaining),
                            ).props("flat")

        _add_tiles(0, limit)
        footer()


def _open_gallery_image(row: dict[str, Any], *, enhance: bool) -> None:
    """Show a gallery image as large as fits the screen, in a dialog deleted
    on close."""
    # The text goes beside the image, so the image gets the full height -- or
    # below it on a narrow screen.
    with (
        ui.dialog().props("maximized") as dialog,
        ui.card().classes("w-full h-full p-2 no-wrap sm:flex-row"),
    ):
        image = (
            ui.image(
                downlinked_files.file_preview_url(row["file_key"], enhance=enhance)
            )
            .props('fit="contain"')
            .classes("grow min-w-0 min-h-0 self-stretch")
        )
        with ui.column().classes("w-full sm:w-60 shrink-0 gap-2"):
            ui.button(icon="close", on_click=dialog.close).props(
                'flat round dense aria-label="Close"'
            ).classes("self-end").tooltip("Close")
            ui.label(row["file_path"]).classes("text-lg font-medium break-all")
            if timestamp := row["file_timestamp"]:
                ui.label(f"{_when(timestamp)} UTC").classes("text-caption")
            ui.switch(
                "Enhance contrast",
                value=enhance,
                on_change=lambda e: image.set_source(
                    downlinked_files.file_preview_url(
                        row["file_key"], enhance=bool(e.value)
                    )
                ),
            ).tooltip(_ENHANCE_TOOLTIP)
            ui.button("File details", icon="description").props(
                f'type=a href="{file_page_url(row["file_key"])}"'
            )
    dialog.on("hide", dialog.delete)
    dialog.open()


# Ctrl-click and the like still open the file's page in a new tab.
_TILE_CLICK_JS_HANDLER = """(e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    emit();
}"""


def _gallery_tile(row: dict[str, Any], *, enhance: bool, show_kp: bool) -> None:
    status = downlinked_files.status_text(row)
    with (
        ui.link(target=file_page_url(row["file_key"]))
        .classes("no-underline text-inherit")
        .on(
            "click",
            lambda: _open_gallery_image(row, enhance=enhance),
            js_handler=_TILE_CLICK_JS_HANDLER,
        ),
        ui.card().tight().classes("w-full h-full hover:shadow-lg"),
    ):
        ui.image(
            downlinked_files.file_preview_url(row["file_key"], enhance=enhance)
        ).props('loading="lazy" fit="contain" no-spinner').classes(
            "w-full bg-grey-2"
        ).style(f"height: {GALLERY_THUMBNAIL_HEIGHT_PX}px")
        with ui.column().classes("p-2 gap-0 w-full"):
            ui.label(row["file_path"]).classes("text-sm font-medium break-all")
            if timestamp := row["file_timestamp"]:
                ui.label(f"{_when(timestamp)} UTC").classes("text-caption")
            with ui.row().classes("items-center gap-2"):
                ui.badge(status, color=_STATUS_COLORS.get(status, "grey"))
                ui.label(f"{row['received_fraction']:.0%}").classes(
                    "text-caption text-grey"
                )
                if show_kp and (kp := row.get("kp")) is not None:
                    ui.badge(f"Kp {_kp(kp)}", color=kp_color(kp)).tooltip(
                        "Geomagnetic activity when captured (GFZ)."
                    )


# -- Files table ---------------------------------------------------------------

_FILES_COLUMNS: tuple[dict[str, Any], ...] = (
    {"name": "_open", "label": "", "field": "_open"},
    {"name": "file_path", "label": "File", "field": "file_path", "align": "left"},
    {"name": "content_kind", "label": "Kind", "field": "content_kind", "align": "left"},
    {
        "name": "file_timestamp",
        "label": "File Timestamp (UTC)",
        "field": "file_timestamp",
    },
    {"name": "status", "label": "Downlinked", "field": "status", "align": "left"},
    {
        "name": "received_fraction",
        "label": "Received",
        "field": "received_fraction",
        ":format": "v => v == null ? '' : (v * 100).toFixed(1) + '%'",
    },
    {
        "name": "size",
        "label": "Size",
        "field": "size",
        ":format": "v => v == null ? '' : v.toLocaleString() + ' B'",
    },
    {"name": "listing", "label": "Listing", "field": "listing", "align": "left"},
    {"name": "downlink_count", "label": "Downlinks", "field": "downlink_count"},
    {
        "name": "rejected_downlink_count",
        "label": "Rejected",
        "field": "rejected_downlink_count",
    },
    {"name": "sources", "label": "Seen In", "field": "sources", "align": "left"},
    {"name": "mention_count", "label": "Mentions", "field": "mention_count"},
    {"name": "last_seen", "label": "Last Seen (UTC)", "field": "last_seen"},
    {"name": "last_listed", "label": "Last Listed (UTC)", "field": "last_listed"},
    {
        "name": "last_downlinked",
        "label": "Last Downlinked (UTC)",
        "field": "last_downlinked",
    },
    {"name": "completed", "label": "Completed (UTC)", "field": "completed"},
    {"name": "sha256", "label": "SHA-256", "field": "sha256", "align": "left"},
)

# About the file itself, not when or how it was seen or downlinked.
_SEARCHED_COLUMNS = ("file_path", "content_kind", "file_timestamp", "size", "sha256")

_MENTIONS_CELL_SLOT = r"""
    <q-td :props="props" auto-width>
        <q-btn flat round dense size="sm" icon="history"
            @click="$parent.$emit('show_mentions', props.row.file_path)">
            <q-tooltip>Every response that named this file</q-tooltip>
        </q-btn>
    </q-td>
"""


def _files_card(data_dir: Path, files: pl.DataFrame | None) -> None:
    with ui.card().classes("w-full"):
        ui.label("Files").classes("text-lg font-bold")
        if files is None:
            _loading()
            return
        if files.is_empty():
            _not_run_yet("step_8")
            return

        rows = [
            {
                "file_key": row["file_key"],
                "file_path": row["file_path"],
                "_open": file_page_url(row["file_key"])
                if row["downlink_count"]
                else None,
                "content_kind": row["content_kind"] or "",
                "file_timestamp": _when(row["file_timestamp"]),
                "status": downlinked_files.status_text(row),
                "received_fraction": row["received_fraction"],
                "size": row["file_size"] or row["byte_length"],
                "listing": _LISTING_STATUS_TEXT.get(
                    row["listing_status"], row["listing_status"] or ""
                ),
                "downlink_count": row["downlink_count"],
                "rejected_downlink_count": row["rejected_downlink_count"],
                "sources": _json_list_text(row["sources"], _SOURCE_TEXT),
                "mention_count": row["mention_count"],
                "last_seen": _when(row["last_seen_at"]),
                "last_listed": _when(row["last_listed_at"]),
                "last_downlinked": _when(row["last_downlinked_at"]),
                "completed": _when(row["completed_at"]),
                "sha256": (row["reported_sha256"] or row["sha256"] or "")[:12],
            }
            for row in files.to_dicts()
        ]

        search = ui.row()
        table = ui.table(
            columns=[
                {"name": "_mentions", "label": "", "field": "_mentions"},
                *({**c, "sortable": c["name"] != "_open"} for c in _FILES_COLUMNS),
            ],
            rows=rows,
            row_key="file_key",
            pagination={"rowsPerPage": TABLE_ROWS_PER_PAGE},
        ).classes("w-full")
        table.props("dense flat")
        table.add_slot("body-cell-_mentions", _MENTIONS_CELL_SLOT)
        table.add_slot(
            "body-cell-_open",
            _link_cell_slot("_open", "visibility", "Open the downlinked file"),
        )
        table.add_slot("body-cell-status", _status_cell_slot())
        table.on("show_mentions", lambda e: _show_mentions(data_dir, e.args))
        with search:
            _search_input(
                table, "Search name, kind, timestamp, size, hash", _SEARCHED_COLUMNS
            )

        downlinked = sum(1 for r in rows if r["downlink_count"])
        verified = sum(1 for r in rows if r["status"] == "Verified")
        ui.label(
            f"{plural(len(rows), 'file')}: {downlinked:,} downlinked ({verified:,} "
            f"verified by SHA-256), {len(rows) - downlinked:,} not."
        ).classes("text-caption text-grey")


async def _show_mentions(data_dir: Path, file_path: str) -> None:
    mentions = await run.io_bound(
        downlinked_files.load_file_mentions, data_dir, file_path
    )
    if mentions is None:
        return
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-5xl"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(file_path).classes("text-lg font-bold break-all")
            ui.button(icon="close", on_click=dialog.close).props("flat round dense")
        columns = [
            ("seen_at", "Received (UTC)"),
            ("source", "Source"),
            ("action", "Action"),
            ("file_size", "Size"),
            ("sha256", "SHA-256"),
            ("raw_path", "As Named"),
            ("response_complete", "Complete"),
        ]
        ui.table(
            columns=[
                {"name": f, "label": label, "field": f, "align": "left"}
                for f, label in columns
            ],
            rows=[
                {
                    "_i": i,
                    "seen_at": _when(row["seen_at"]),
                    "source": _SOURCE_TEXT.get(row["source"], row["source"]),
                    "action": row["action"] or "",
                    "file_size": _size(row["file_size"]),
                    "sha256": (row["sha256"] or "")[:16],
                    "raw_path": row["raw_path"],
                    "response_complete": "yes" if row["response_complete"] else "no",
                }
                for i, row in enumerate(mentions.to_dicts())
            ],
            row_key="_i",
            pagination={"rowsPerPage": 20},
        ).classes("w-full").props("dense flat")
    dialog.open()


# -- One file's viewer ---------------------------------------------------------


def _hex_dump(data: bytes) -> str:
    lines = []
    for offset in range(0, len(data), HEX_BYTES_PER_LINE):
        chunk = data[offset : offset + HEX_BYTES_PER_LINE]
        hex_part = " ".join(f"{b:02x}" for b in chunk).ljust(HEX_BYTES_PER_LINE * 3)
        text = "".join(chr(b) if 0x20 <= b < 0x7F else "." for b in chunk)  # noqa: PLR2004
        lines.append(f"{offset:08x}  {hex_part} {text}")
    return "\n".join(lines)


def _summary_row(row: dict[str, Any]) -> None:
    status = downlinked_files.status_text(row)
    expected = orjson.loads(row["expected_sha256s"] or "[]")
    facts = [
        ("Size", _size(row["byte_length"])),
        ("File timestamp (UTC)", _when(row.get("file_timestamp")) or "unknown"),
        (
            "Received",
            f"{row['received_fraction']:.1%} "
            f"({row['good_bytes']:,} downlinked, {row['missing_bytes']:,} missing, "
            f"{row['conflict_bytes']:,} conflicting)",
        ),
        (
            "Downlinks",
            f"{row['downlink_count']:,}"
            + (
                f" (+{row['rejected_downlink_count']:,} rejected)"
                if row["rejected_downlink_count"]
                else ""
            )
            + f", {row['chunk_count']:,} chunks"
            + (
                f" ({row['rescued_chunk_count']:,} filling gaps from nearby)"
                if row.get("rescued_chunk_count")
                else ""
            ),
        ),
        ("First downlinked", _when(row["first_downlinked_at"])),
        ("Last downlinked", _when(row["last_downlinked_at"])),
        ("Completed", _when(row.get("completed_at"))),
        ("SHA-256", row["sha256"]),
        ("Satellite's SHA-256", ", ".join(expected) or "never reported"),
        ("Satellite's range checksums", _range_checksum_counts(row)),
    ]
    with ui.row().classes("items-center gap-2"):
        ui.badge(status, color=_STATUS_COLORS.get(status, "grey")).classes("text-sm")
    with ui.grid(columns="auto 1fr").classes("gap-x-4 gap-y-1 text-sm"):
        for label, value in facts:
            ui.label(label).classes("text-grey")
            ui.label(value).classes("break-all")


def _at_capture_card(
    file_timestamp: datetime, kp: float | None, position: dict[str, Any] | None
) -> None:
    """The space weather, satellite position, Sun and Moon at `file_timestamp`."""
    with ui.card().props("flat bordered").classes("gap-1"):
        ui.label("At File Timestamp").classes("font-medium")
        with ui.grid(columns="auto auto").classes(
            "gap-x-4 gap-y-1 text-sm items-center"
        ):
            ui.label("Kp").classes("text-grey")
            if kp is None:
                ui.label("unknown")
            else:
                with ui.element():  # keeps the badge its own size in the grid
                    ui.badge(_kp(kp), color=kp_color(kp)).tooltip(
                        "Geomagnetic activity then (GFZ)."
                    )
            ui.label("Sub-satellite point").classes("text-grey")
            if position is None:
                ui.label("unknown (no TLE from before then)")
            else:
                lat, lon = position["latitude_deg"], position["longitude_deg"]
                ui.label(f"{lat:.3f}°, {lon:.3f}°").tooltip(
                    "Latitude, longitude (WGS-84), SGP4-propagated."
                )
                age = position["time"] - position["tle_epoch"]
                ui.label("From TLE").classes("text-grey")
                ui.label(
                    f"{_when(position['tle_epoch'])} UTC "
                    f"({age.total_seconds() / 3600:.1f} h before)"
                )
                sun, moon = (
                    position["sun_elevation_deg"],
                    position["moon_elevation_deg"],
                )
                ui.label("Sun elevation").classes("text-grey")
                ui.label(
                    f"{sun:.1f}° ({downlinked_files.gallery_lighting(sun)})"
                ).tooltip(
                    "Above (+) or below (-) the horizon at the sub-satellite "
                    "point. Day/Night is as the Image Gallery's filter."
                )
                ui.label("Moon elevation").classes("text-grey")
                ui.label(f"{moon:.1f}° ({'Up' if moon >= 0 else 'Down'})").tooltip(
                    "Above (+) or below (-) the horizon at the sub-satellite point."
                )
            phase, lit = orbit.moon_phase(file_timestamp)
            ui.label("Moon phase").classes("text-grey")
            ui.label(f"{phase}, {lit:.0%} lit").tooltip(
                "The share of the Moon's disc that was sunlit."
            )


_CHECKSUM_KIND_LABELS = {"sha256": "SHA-256", "crc16": "CRC16"}


def _range_checksum_counts(row: dict[str, Any]) -> str:
    """E.g. "3 SHA-256, 21 CRC16" -- the list itself is
    `_range_checksums_section`'s."""
    kinds = [
        kind
        for _, _, kind, _ in orjson.loads(row.get("expected_range_checksums") or "[]")
    ]
    counts = [
        f"{kinds.count(kind)} {label}"
        for kind, label in _CHECKSUM_KIND_LABELS.items()
        if kind in kinds
    ]
    return ", ".join(counts) or "never reported"


def _range_checksums_section(file: downlinked_files.DownlinkedFile) -> None:
    """Every range checksum the satellite reported, collapsed: its bytes,
    kind, value, and whether the bytes here match it."""
    checksums = orjson.loads(file.row.get("expected_range_checksums") or "[]")
    if not checksums:
        return
    downlinked = [
        (s.start, s.end) for s in file.result.segments if s.status is ByteStatus.GOOD
    ]

    def matches(start: int, end: int, kind: str, value: str) -> str:
        if not any(a <= start and end <= b for a, b in downlinked):
            return "not all downlinked"
        return "yes" if checksum_matches(kind, value, file.data[start:end]) else "NO"

    rows = [
        {
            "_i": i,
            "bytes": f"{start:,}-{end:,}",
            "kind": _CHECKSUM_KIND_LABELS.get(kind, kind),
            "value": value,
            "matches": matches(start, end, kind, value),
        }
        for i, (start, end, kind, value) in enumerate(sorted(checksums))
    ]
    with ui.expansion(f"Satellite's range checksums ({len(rows)})").classes(
        "w-full text-sm"
    ):
        ui.table(
            columns=[
                {"name": f, "label": label, "field": f, "align": "left"}
                for f, label in (
                    ("bytes", "Bytes"),
                    ("kind", "Kind"),
                    ("value", "Checksum"),
                    ("matches", "Matches"),
                )
            ],
            rows=rows,
            row_key="_i",
            pagination={"rowsPerPage": 20},
        ).classes("w-full").props("dense flat")


def _capture_metadata_card(metadata: str) -> None:
    with ui.card().classes("w-full"):
        ui.label("Capture Metadata").classes("text-lg font-bold")
        ui.label(
            "Embedded in the file by camera_capture_v2/v3, right before the "
            "capture: by the OBC's clock, and the ADCS's state then."
        ).classes("text-caption text-grey")
        with ui.row().classes("w-full gap-12"):
            for section, facts in downlinked_files.capture_metadata_sections(
                metadata
            ).items():
                if not facts:
                    continue
                with ui.column().classes("gap-1"):
                    ui.label(section).classes("font-medium")
                    with ui.grid(columns="auto 1fr").classes("gap-x-4 gap-y-1 text-sm"):
                        for label, value in facts:
                            ui.label(label).classes("text-grey")
                            ui.label(value).classes("break-all")
        with ui.expansion("Raw JSON").classes("w-full"):
            ui.code(pretty_json(orjson.loads(metadata)), language="json").classes(
                "w-full"
            )


_SATELLITE_COLOR, _CENTRE_COLOR, _TARGET_COLOR = "#facc15", "#22d3ee", "#f472b6"
_TRACK_COLOR = "#ffffff"
_GLOBE_RADIUS = 100
_EARTH_RADIUS_M = 6_371_000
# How far the globe turns each way: further, and the camera, which goes round the
# satellite, could end up underground.
_GLOBE_MAX_TURN_DEG = 75


def _globe_option(look: image_map.CaptureLook) -> dict[str, Any]:
    """The satellite, its ground point, and a line to each point it looked at,
    on a globe with heights to scale."""

    def lon_lat_h(point: image_map.Point) -> list[float]:
        lat, lon, height_m = point
        return [lon, lat, height_m]

    satellite = lon_lat_h(look.satellite)
    lat, lon, height_m = look.satellite
    # The highest point, so drawn at the globe's outer radius.
    satellite_radius = _GLOBE_RADIUS * (1 + height_m / _EARTH_RADIUS_M)
    below = [*satellite[:2], 0.0]
    # Sized so that each still shows round the next, one behind the other.
    ends = [
        ("Satellite", _SATELLITE_COLOR, 18, below, [satellite, below]),
        (
            "Picture's centre",
            _CENTRE_COLOR,
            13,
            look.centre or look.aurora_centre,
            None,
        ),
        ("ADCS target", _TARGET_COLOR, 8, look.target, None),
    ]

    def line(
        points: list[list[float]], color: str, width: float, opacity: float = 1
    ) -> dict[str, Any]:
        return {
            "type": "lines3D",
            "coordinateSystem": "globe",
            "silent": True,
            "polyline": True,
            "lineStyle": {"color": color, "width": width, "opacity": opacity},
            "data": [{"coords": points}],
        }

    lines = [
        (look.track_before, _TRACK_COLOR, 2, 0.35),
        (look.track_after, _TRACK_COLOR, 2, 1),
        # The picture's top edge is heavier, to show which way round it is.
        *((edge, _CENTRE_COLOR, 2 if i else 6, 1) for i, edge in enumerate(look.edges)),
    ]
    series = [
        line([lon_lat_h(p) for p in points], *style)
        for points, *style in lines
        if len(points) > 1
    ]
    for name, color, size, end, points in ends:
        if end is None:
            continue
        at = lon_lat_h(end) if points is None else end
        series += [
            {
                "name": name,
                "coordinateSystem": "globe",
                "silent": True,
                "type": "scatter3D",
                "symbolSize": size,
                "itemStyle": {"color": color, "opacity": 1},
                "data": points or [at],
            },
            line([satellite, at], color, 3),
        ]
    return {
        "globe": {
            "baseTexture": preview_image_url(
                countries.world_map_png(), "image/png", "world.png"
            ),
            "shading": "color",
            "globeRadius": _GLOBE_RADIUS,
            "globeOuterRadius": satellite_radius,
            "viewControl": {
                "autoRotate": False,
                "targetCoord": [lon, lat],
                "minAlpha": max(lat - _GLOBE_MAX_TURN_DEG, -90),
                "maxAlpha": min(lat + _GLOBE_MAX_TURN_DEG, 90),
                "minBeta": lon + 90 - _GLOBE_MAX_TURN_DEG,
                "maxBeta": lon + 90 + _GLOBE_MAX_TURN_DEG,
                # Turn about the satellite (y is north, x towards longitude 0).
                "center": (
                    satellite_radius
                    * pointing.up_vector(lat, lon)[[0, 2, 1]]
                    * (1, 1, -1)
                ).tolist(),
                # From the satellite, less the globe's radius (which ECharts adds).
                "distance": 37 - _GLOBE_RADIUS,
                "minDistance": 10 - _GLOBE_RADIUS,
                "zoomSensitivity": 5,  # The default, 1, crawls.
            },
        },
        "series": series,
    }


def _look_text(ahead_deg: float, left_deg: float) -> str:
    """How far off straight down the camera looked, e.g. "34° off straight down:
    30° ahead, 17° left"."""
    off = math.degrees(
        math.acos(math.cos(math.radians(ahead_deg)) * math.cos(math.radians(left_deg)))
    )
    return (
        f"{off:.0f}° off straight down: "
        f"{abs(ahead_deg):.0f}° {'ahead' if ahead_deg >= 0 else 'behind'}, "
        f"{abs(left_deg):.0f}° {'left' if left_deg >= 0 else 'right'}"
    )


def _location_card(look: image_map.CaptureLook) -> None:
    """Where the satellite was, and where the camera looked, on a globe."""
    points: list[tuple[str, str, image_map.Point | None, str]] = [
        (
            "Satellite is over",
            _SATELLITE_COLOR,
            look.satellite,
            "SGP4-propagated from the TLE before the file's timestamp.",
        ),
        (
            "Picture's centre",
            _CENTRE_COLOR,
            look.centre,
            "Where it meets the ground, by the ADCS's attitude estimate, so expect "
            "it tens of km off.",
        ),
        (
            "ADCS target",
            _TARGET_COLOR,
            look.target,
            "What the ADCS was told to track, converted from its geocentric "
            "latitude and altitude above the equatorial radius (as in the "
            "metadata) to a map (WGS-84) position.",
        ),
    ]
    missing = {
        "Picture's centre": "past the horizon"
        if look.has_attitude
        else "unknown (no ADCS attitude)",
        "ADCS target": "not tracking a target",
    }
    with ui.card().classes("w-full"):
        ui.label("Location").classes("text-lg font-bold")
        with ui.row().classes("w-full items-start gap-8"):
            ui.echart(_globe_option(look), enable_3d=True).classes(
                "h-96 flex-1 min-w-[min(24rem,100%)]"
            )
            with ui.column().classes("flex-1 min-w-[min(24rem,100%)] gap-4"):
                for label, color, point, tooltip in points:
                    with ui.column().classes("gap-0"):
                        with ui.row().classes("items-center gap-2"):
                            ui.icon("circle", size="xs").style(f"color: {color}")
                            ui.label(label).classes("text-sm text-grey").tooltip(
                                tooltip
                            )
                        if point is None:
                            ui.label(missing[label])
                        else:
                            lat, lon, height_m = point
                            ui.label(countries.place_text(lat, lon)).classes(
                                "font-medium"
                            )
                            # Rounding error can leave the ground just below 0.
                            km = abs(round(height_m / 1000))
                            ui.label(
                                f"{lat:.2f}°, {lon:.2f}°, "
                                + (f"{km:,} km up" if km else "on the ground")
                            ).classes("text-sm")
                        if color == _CENTRE_COLOR and look.ahead_left_deg is not None:
                            ui.label(_look_text(*look.ahead_left_deg)).classes(
                                "text-sm"
                            ).tooltip("Relative to the direction of travel.")
                        if color == _CENTRE_COLOR and look.aurora_centre is not None:
                            lat, lon, height_m = look.aurora_centre
                            ui.label(
                                f"If it's aurora ({height_m / 1000:.0f} km up): "
                                f"{lat:.2f}°, {lon:.2f}°, "
                                f"{countries.place_text(lat, lon)}"
                            ).classes("text-sm text-grey")
                ui.label(
                    (
                        "Blue outline: what the picture covers, its top edge heavier. "
                        if any(look.edges)
                        else ""
                    )
                    + "White line: the ground track, faint for the 5 minutes before "
                    "and bright for the 5 after. Drag to turn the globe, scroll to "
                    "zoom."
                ).classes("text-caption text-grey")


def _preview_section(file: downlinked_files.DownlinkedFile) -> None:
    row = file.row
    if row["preview_media_type"]:
        with ui.card().classes("w-full"):
            ui.label(row["preview_label"]).classes("text-lg font-bold")
            url = downlinked_files.file_preview_url(row["file_key"])
            image = (
                ui.image(url)
                .props("fit=contain")
                .classes("max-w-full")
                .style("max-height: 80vh")
            )
            with ui.row().classes("items-center gap-4"):
                open_button = ui.button("Open image", icon="open_in_new").props(
                    f'type=a href="{url}" target=_blank flat dense'
                )

                def _enhance(e: ValueChangeEventArguments) -> None:
                    url = downlinked_files.file_preview_url(
                        row["file_key"], enhance=bool(e.value)
                    )
                    image.set_source(url)
                    open_button.props(f'href="{url}"')

                ui.switch("Enhance contrast", on_change=_enhance).tooltip(
                    _ENHANCE_TOOLTIP
                )
    if row["content_kind"] == "text":
        text = (
            file.data[:TEXT_PREVIEW_BYTES]
            .decode("utf-8", errors="replace")
            .replace("\x00", "\N{SYMBOL FOR NULL}")
        )
        with ui.card().classes("w-full"):
            ui.label("Text").classes("text-lg font-bold")
            if len(file.data) > TEXT_PREVIEW_BYTES:
                ui.label(
                    f"The first {TEXT_PREVIEW_BYTES // 1024} KiB. Missing bytes "
                    "show as ␀."
                ).classes("text-caption text-grey")
            ui.code(text, language="text").classes("w-full max-h-[60vh] overflow-auto")
    elif row["content_kind"] == "binary":
        with ui.card().classes("w-full"):
            ui.label("Hex").classes("text-lg font-bold")
            ui.label(
                f"The first {min(len(file.data), HEX_PREVIEW_BYTES):,} bytes "
                "(missing bytes read as 00 -- see the coverage map)."
            ).classes("text-caption text-grey")
            ui.code(_hex_dump(file.data[:HEX_PREVIEW_BYTES]), language="text").classes(
                "w-full max-h-[60vh] overflow-auto"
            )


_DOWNLINK_COLUMNS = (
    ("started_at", "Started (UTC)"),
    ("ended_at", "Ended (UTC)"),
    ("attributions", "Tied By"),
    ("chunk_count", "Chunks"),
    ("offsets", "Offsets"),
    ("bytes_received", "Bytes"),
    ("header", "Header"),
    ("rejected_reason", "Rejected Because"),
)


def _downlinks_card(downlinks: pl.DataFrame) -> None:
    with ui.card().classes("w-full"):
        ui.label("Downlinks").classes("text-lg font-bold")
        ui.label(
            "Each run of this file's chunks. A rejected downlink disagreed "
            "with the rest of the file (before firmware issue #653's fix, a "
            "new downlink could carry the previous file's bytes), and is left "
            'out of it. One tied "nearby" was unattributed chunks received '
            "within minutes of this file's downlinks, taken only to fill its "
            "gaps without disagreeing with any byte (and, from across a "
            "header, only if that completed the file with the satellite's "
            "SHA-256)."
        ).classes("text-caption text-grey")
        rows = [
            {
                "_i": i,
                "started_at": _when(row["started_at"]),
                "ended_at": _when(row["ended_at"]),
                "attributions": _json_list_text(row["attributions"], _ATTRIBUTION_TEXT),
                "chunk_count": f"{row['chunk_count']:,}",
                "offsets": f"{row['offset_min']:,} to {row['offset_end']:,}",
                "bytes_received": f"{row['bytes_received']:,}",
                "header": (
                    f"{row['header_action']} @ {_when(row['header_received_at'])}"
                    if row["header_action"]
                    else ""
                ),
                "rejected_reason": row["rejected_reason"] or "",
            }
            for i, row in enumerate(downlinks.to_dicts())
        ]
        ui.table(
            columns=[
                {"name": f, "label": label, "field": f, "align": "left"}
                for f, label in _DOWNLINK_COLUMNS
            ],
            rows=rows,
            row_key="_i",
            pagination={"rowsPerPage": 20},
        ).classes("w-full").props("dense flat")


_RANGE_COLUMNS = (
    ("status", "Status"),
    ("start", "Start Offset"),
    ("length", "Length (B)"),
    ("end", "End Offset"),
    ("already_received", "Already Received (B)"),
    ("downlink_time", f"Downlink Time @ {DOWNLINK_BYTES_PER_SEC} B/s"),
)


def _ranges_card(file: downlinked_files.DownlinkedFile) -> None:
    @ui.refreshable
    def table() -> None:
        ranges = downlinked_files.join_downlink_ranges(
            file.result.segments, int((join_input.value or 0) * 1024)
        )
        rows = [
            {
                "_i": i,
                "status": "Missing" if r.needed else "Received",
                "start": f"{r.start:,}",
                "length": f"{r.end - r.start:,}",
                "end": f"{r.end:,}",
                "already_received": f"{r.already_received:,}"
                if r.already_received
                else "",
                "downlink_time": duration_str(
                    (r.end - r.start) / DOWNLINK_BYTES_PER_SEC
                ),
            }
            for i, r in enumerate(ranges)
            if r.needed or not only_missing.value
        ]
        t = ui.table(
            columns=[
                {"name": f, "label": label, "field": f, "align": "left"}
                for f, label in _RANGE_COLUMNS
            ],
            rows=rows,
            row_key="_i",
            pagination={"rowsPerPage": TABLE_ROWS_PER_PAGE},
        ).classes("w-full")
        t.props("dense flat")
        t.add_slot(
            "body-cell-status",
            '<q-td :props="props"><q-badge :label="props.value" '
            ":color=\"props.value === 'Missing' ? 'negative' : 'positive'\" />"
            "</q-td>",
        )
        needed = [r for r in ranges if r.needed]
        needed_bytes = sum(r.end - r.start for r in needed)
        ui.label(
            f"{plural(len(needed), 'range')} to re-request: {needed_bytes:,} B, "
            f"~{duration_str(needed_bytes / DOWNLINK_BYTES_PER_SEC)} at "
            f"{DOWNLINK_BYTES_PER_SEC} B/s."
        ).classes("text-caption text-grey")

    with ui.card().classes("w-full"):
        ui.label("Byte Ranges").classes("text-lg font-bold")
        ui.label(
            "Missing ranges include conflicting bytes. Received ranges shorter "
            "than the join size, between two missing ones, are folded into "
            "them, so fewer, larger re-downlink requests cover the file."
        ).classes("text-caption text-grey")
        with ui.row().classes("items-center gap-4"):
            join_input = (
                ui.number(
                    "Join received ranges smaller than (KiB)",
                    value=DEFAULT_JOIN_BELOW_KIB,
                    min=0,
                    on_change=lambda _: table.refresh(),
                )
                .props("dense outlined")
                .classes("w-72")
            )
            only_missing = ui.switch(
                "Only missing", value=True, on_change=lambda _: table.refresh()
            )
        table()


def _file_viewer(  # noqa: PLR0913 -- one per thing loaded
    file: downlinked_files.DownlinkedFile | None,
    downlinks: pl.DataFrame,
    file_key: str,
    mpi_collection_starts: list[datetime],
    position: dict[str, Any] | None,
    look: image_map.CaptureLook | None,
) -> None:
    if file is None:
        ui.label(f"No downlinked file {file_key!r} -- it may be from an older run.")
        return
    row = file.row
    with ui.card().classes("w-full"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(row["file_path"]).classes("text-xl font-bold break-all")
            ui.button(
                f"Download {downlinked_files.download_filename(row)}", icon="download"
            ).props(
                f'type=a href="{downlinked_files.file_download_url(row["file_key"])}"'
            )
        # Side by side when there's room; the card wraps below when not.
        with ui.row().classes("w-full items-start gap-4"):
            # About one SHA-256 line wide, so values never break mid-word.
            with ui.column().classes("flex-1 min-w-[min(44rem,100%)] gap-2"):
                _summary_row(row)
            if (file_timestamp := row.get("file_timestamp")) is not None:
                _at_capture_card(file_timestamp, row.get("kp"), position)
        _range_checksums_section(file)
        if mpi_collection_starts:
            with ui.row().classes("items-center gap-2"):
                ui.label("MPI collections in this file:").classes("text-sm text-grey")
                for started_at in mpi_collection_starts:
                    ui.button(f"{_when(started_at)} UTC", icon="ssid_chart").props(
                        f"flat dense no-caps type=a "
                        f'href="{vis_page_url(collection_key(started_at))}"'
                    ).tooltip("View in MPI Vis")
    if metadata := row.get("file_metadata"):
        _capture_metadata_card(metadata)
    _preview_section(file)
    if look is not None:
        _location_card(look)
    with ui.card().classes("w-full"):
        ui.label("Byte Coverage").classes("text-lg font-bold")
        if file.result.span_bytes > MAX_COVERAGE_MAP_BYTES:
            ui.label("Too big to map.").classes("text-caption text-grey")
        else:
            coverage_map(
                file.result,
                [tuple(r) for r in orjson.loads(row.get("confirmed_ranges") or "[]")],
            )
    _ranges_card(file)
    _downlinks_card(downlinks)


# -- The page ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ListData:
    files: pl.DataFrame


@dataclass(frozen=True, slots=True)
class _ViewerData:
    file: downlinked_files.DownlinkedFile | None
    downlinks: pl.DataFrame
    mpi_collection_starts: list[datetime]
    position: dict[str, Any] | None  # `downlinked_files.capture_position`
    look: image_map.CaptureLook | None  # Of an image.


def _load_list_data(data_dir: Path) -> _ListData:
    """Blocking -- run it via `run.io_bound`."""
    return _ListData(
        files=downlinked_files.load_downlinked_files(data_dir),
    )


def _load_viewer_data(data_dir: Path, file_key: str) -> _ViewerData:
    """Blocking -- run it via `run.io_bound`."""
    file = downlinked_files.load_downlinked_file(data_dir, file_key)
    position = (
        downlinked_files.capture_position(data_dir, timestamp)
        if file is not None and (timestamp := file.row.get("file_timestamp"))
        else None
    )
    return _ViewerData(
        file=file,
        downlinks=downlinked_files.load_file_downlink_time_periods(data_dir, file_key),
        mpi_collection_starts=mpi_collections.collection_starts_for_file(
            data_dir, file.row["file_path"]
        )
        if file is not None and file.row["file_path"]
        else [],
        position=position,
        look=image_map.capture_look(
            data_dir,
            file.row["file_timestamp"],
            file.row.get("file_metadata"),
            position["sun_elevation_deg"],
        )
        if file is not None
        and position is not None
        and file.row["preview_media_type"] is not None
        else None,
    )


def back_target(referer: str | None) -> tuple[str, str]:
    """A file viewer's back button's (href, tooltip): the Image Gallery if
    that's where it was opened from (by the request's `Referer`), else the
    list of files."""
    if referer and urlparse(referer).path == IMAGE_GALLERY_PATH:
        return IMAGE_GALLERY_PATH, "Image Gallery"
    return SATELLITE_FILES_PATH, "All files"


def build_satellite_files_page(
    data_dir: Path, *, file_key: str | None = None, referer: str | None = None
) -> None:
    """The page -- the list of files, or with `file_key` that file's viewer
    (see `back_target` for `referer`)."""

    @ui.refreshable
    def content(data: _ListData | _ViewerData | None) -> None:
        if file_key is not None:
            if data is None:
                _loading()
            else:
                assert isinstance(data, _ViewerData)
                _file_viewer(
                    data.file,
                    data.downlinks,
                    file_key,
                    data.mpi_collection_starts,
                    data.position,
                    data.look,
                )
            return
        list_data = data if isinstance(data, _ListData) else None
        _files_card(data_dir, list_data and list_data.files)

    # Loads in a thread, then rebuilds synchronously -- see
    # `pipeline_status_page.build_pipeline_status_page._reload`. A None
    # result is only when the server's shutting down.
    async def _reload() -> None:
        data = await (
            run.io_bound(_load_viewer_data, data_dir, file_key)
            if file_key is not None
            else run.io_bound(_load_list_data, data_dir)
        )
        if data is not None:
            content.refresh(data)

    with page_shell():
        with ui.row().classes("items-center gap-2"):
            if file_key is not None:
                href, tooltip = back_target(referer)
                ui.button(icon="arrow_back").props(
                    f'flat round type=a href="{href}"'
                ).tooltip(tooltip)
            ui.label("Satellite Files").classes("text-2xl font-bold")
        content(None)

    ui.timer(0, _reload, once=True)


def build_image_gallery_page(data_dir: Path) -> None:
    """Every image among the reassembled files, each opening full screen, with a
    button to its viewer."""

    @ui.refreshable
    def content(images: pl.DataFrame | None) -> None:
        _gallery_card(
            images,
            sort_select.value,
            descending=direction_select.value,
            lighting=lighting_select.value,
            complete_only=bool(complete_switch.value),
            enhance=bool(enhance_switch.value),
            captured=time_range(start_input, end_input),
        )

    def _refilter() -> None:
        content.refresh()

    async def _load() -> None:
        images = await run.io_bound(downlinked_files.load_gallery_images, data_dir)
        if images is not None:
            content.refresh(images)

    with page_shell():
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Image Gallery").classes("text-2xl font-bold")
            with ui.row().classes("items-center gap-2"):
                sort_select = ui.select(
                    list(downlinked_files.GALLERY_SORTS),
                    value=next(iter(downlinked_files.GALLERY_SORTS)),
                    label="Sort by",
                    on_change=lambda _: _refilter(),
                ).classes("w-48")
                direction_select = ui.select(
                    {True: "Descending", False: "Ascending"},
                    value=True,
                    label="Direction",
                    on_change=lambda _: _refilter(),
                ).classes("w-36")
                start_input, end_input = time_range_inputs(_refilter)
                lighting_select = (
                    ui.select(
                        list(downlinked_files.GALLERY_LIGHTING),
                        value="All",
                        label="Day/night",
                        on_change=lambda _: _refilter(),
                    )
                    .classes("w-32")
                    .tooltip(
                        "Whether the Sun was up under the satellite when the "
                        "image was captured."
                    )
                )
                complete_switch = ui.switch(
                    "Complete only", on_change=lambda _: _refilter()
                ).tooltip(
                    "Hide images not fully downlinked, or cut short by the camera."
                )
                enhance_switch = ui.switch(
                    "Enhance contrast", on_change=lambda _: _refilter()
                ).tooltip(_ENHANCE_TOOLTIP)
                ui.button("View on Globe", icon="open_in_new").props(
                    f'type=a href="{GLOBE_VIEWER_URL}" target=_blank flat'
                )
        content(None)

    ui.timer(0, _load, once=True)
