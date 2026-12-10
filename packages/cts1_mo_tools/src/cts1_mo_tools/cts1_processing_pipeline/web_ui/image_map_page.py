"""The "Image Map" page: camera images projected onto a map, where they were
taken -- night images onto the aurora's layer. See `image_map` for how.
"""

from __future__ import annotations

__all__ = ["IMAGE_MAP_PATH", "build_image_map_page"]

import os
from dataclasses import dataclass, field
from datetime import UTC
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from nicegui import run, ui

from . import downlinked_files, image_map
from .downlinked_files_page import file_page_url, time_range, time_range_inputs
from .layout import page_shell

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl
    from nicegui.elements.leaflet.leaflet_layer import Layer

IMAGE_MAP_PATH = "/image-map"

# Dark, so night images and aurora stand out.
_TILES = "https://basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}{r}.png"
# Without it, every tile is an "API key required" watermark. See .env.sample:
# CARTO's terms have browsers fetch tiles directly, so the key is public.
CARTO_API_KEY_ENV = "CARTO_API_KEY"
_TILES_ATTRIBUTION = (
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> '
    'contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
)

_ABOUT = (
    "Placed from the satellite's position (SGP4 from the TLE before each "
    "capture) and the ADCS attitude in each image's metadata, with the picam's "
    "fitted lens. Night images are projected onto the aurora's layer, "
    f"{image_map.AURORA_HEIGHT_M / 1000:g} km up; day images onto the ground. "
    "Expect them a few degrees (tens of km) off."
)


def _tiles_url() -> str:
    key = os.environ.get(CARTO_API_KEY_ENV)
    return f"{_TILES}?{urlencode({'key': key})}" if key else _TILES


def _label(row: dict[str, Any]) -> str:
    when = row["file_timestamp"].astimezone(UTC)
    layer = "aurora layer" if row["height_m"] else "ground"
    return f"{when:%Y-%m-%d %H:%M:%S} UTC -- {row['file_path']} ({layer})"


def _bounds(row: dict[str, Any]) -> list[list[float]]:
    south, west, north, east = row["bounds"]
    return [[south, west], [north, east]]


def _fit(leaflet: ui.leaflet, bounds: list[list[float]]) -> None:
    leaflet.run_map_method("fitBounds", bounds)  # pyright: ignore[reportUnknownMemberType]


@ui.refreshable
def _image_list(placed: list[dict[str, Any]] | None, leaflet: ui.leaflet) -> None:
    if placed is None:
        ui.spinner()
        return
    ui.label(f"{len(placed):,} image(s) placed.").classes("text-caption text-grey")
    if not placed:
        ui.label(
            "No dated images match -- an image needs a capture time, and a TLE "
            "from before it."
        ).classes("text-sm")
    with ui.column().classes("w-full gap-1 max-h-[70vh] overflow-auto"):
        for row in reversed(placed):  # newest first
            with ui.row().classes("w-full items-center gap-1 no-wrap"):
                ui.button(
                    icon="center_focus_strong",
                    on_click=partial(_fit, leaflet, _bounds(row)),
                ).props("flat round dense").tooltip("Zoom to it")
                ui.link(_label(row), file_page_url(row["file_key"])).classes(
                    "text-xs break-all"
                )
                if row["assumed_nadir"]:
                    ui.icon("help_outline", size="xs").tooltip(
                        "No ADCS attitude in its metadata: assumed straight down."
                    )


@dataclass
class _ImageMap:
    data_dir: Path
    leaflet: ui.leaflet
    start: ui.input
    end: ui.input
    lighting: ui.select
    complete_only: ui.switch
    enhance: ui.switch
    opacity: ui.slider
    images: pl.DataFrame | None = None
    overlays: list[Layer] = field(default_factory=list["Layer"])

    def _placed(self) -> list[dict[str, Any]]:
        if self.images is None or self.images.is_empty():
            return []
        shown = downlinked_files.filter_gallery_images(
            self.images,
            self.lighting.value,
            complete_only=bool(self.complete_only.value),
            **time_range(self.start, self.end),
        ).sort("file_timestamp")
        return image_map.load_map_images(self.data_dir, shown)

    async def redraw(self) -> None:
        placed = await run.io_bound(self._placed) or []
        for layer in self.overlays:
            self.leaflet.remove_layer(layer)
        # Oldest first, so the newest is drawn on top.
        self.overlays = [
            self.leaflet.image_overlay(
                url=image_map.image_map_overlay_url(
                    row["file_key"], enhance=bool(self.enhance.value)
                ),
                bounds=_bounds(row),
                options={"opacity": self.opacity.value},
            )
            for row in placed
        ]
        _image_list.refresh(placed, self.leaflet)

    async def reload(self) -> None:
        self.images = await run.io_bound(
            downlinked_files.load_gallery_images, self.data_dir
        )
        await self.redraw()

    def set_opacity(self) -> None:
        for layer in self.overlays:
            layer.run_method("setOpacity", self.opacity.value)


def build_image_map_page(data_dir: Path) -> None:
    """Every dated camera image, projected onto a map."""
    with page_shell():
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Image Map").classes("text-2xl font-bold")
            with ui.row().classes("items-center gap-2"):
                # `page` is made below, once every control exists.
                start, end = time_range_inputs(lambda: page.redraw())  # noqa: PLW0108
                lighting = ui.select(
                    list(downlinked_files.GALLERY_LIGHTING),
                    value="Night",
                    label="Day/night",
                ).classes("w-32")
                complete_only = ui.switch("Complete only")
                enhance = ui.switch("Enhance contrast", value=True).tooltip(
                    "Stretch the brightness hard, to see aurora and city lights "
                    "in night photos."
                )
                ui.label("Opacity").classes("text-sm")
                opacity = ui.slider(min=0, max=1, step=0.05, value=0.9).classes("w-28")
                refresh = ui.button("Refresh", icon="refresh")
        ui.label(_ABOUT).classes("text-caption text-grey")
        with ui.row().classes("w-full no-wrap gap-4 items-start"):
            leaflet = ui.leaflet(center=(62.0, -90.0), zoom=3).classes("grow h-[75vh]")
            leaflet.clear_layers()
            leaflet.tile_layer(
                url_template=_tiles_url(),
                options={"attribution": _TILES_ATTRIBUTION, "maxZoom": 12},
            )
            with ui.card().classes("w-96 shrink-0"):
                ui.label("Images").classes("font-bold")
                _image_list(None, leaflet)

    page = _ImageMap(
        data_dir, leaflet, start, end, lighting, complete_only, enhance, opacity
    )
    for control in (lighting, complete_only, enhance):
        control.on_value_change(page.redraw)
    opacity.on_value_change(page.set_opacity)
    refresh.on_click(page.reload)
    ui.timer(0, page.reload, once=True)
