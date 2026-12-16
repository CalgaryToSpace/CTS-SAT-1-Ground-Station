"""The "Image Map" page: camera images projected onto a map, where they were
taken -- night images onto the aurora's layer. See `image_map` for how.
"""

from __future__ import annotations

__all__ = ["IMAGE_MAP_PATH", "build_image_map_page"]

import html
import os
from dataclasses import dataclass, field
from datetime import UTC
from functools import partial
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from nicegui import run, ui

from cts1_mo_tools.plural import plural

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

# The polar maps' layers: NASA GIBS' EPSG:3413 / EPSG:3031 tiles (no key),
# as (layer, tile matrix set, format, deepest zoom it has). Blue Marble is
# daytime imagery, dimmed (`_DIM_CSS`) so night images still stand out.
_GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg{epsg}/best/{layer}/default/{tms}/{{z}}/{{y}}/{{x}}.{ext}"
_GIBS_LAYERS = (
    ("BlueMarble_ShadedRelief_Bathymetry", "500m", "jpeg", 4),
    ("Coastlines", "250m", "png", 5),
)
_GIBS_EPSG = {"arctic": 3413, "antarctic": 3031}
_GIBS_ATTRIBUTION = (
    'Imagery: <a href="https://earthdata.nasa.gov/gibs">NASA GIBS</a> (Blue Marble)'
)
_DIM_CSS = ".cts1-dim { filter: brightness(0.45) saturate(0.6); }"

_PROJECTIONS = {
    "mercator": "Mercator",
    "arctic": "Arctic (polar)",
    "antarctic": "Antarctic (polar)",
}

_ABOUT = (
    "Placed from the satellite's position (SGP4 from the TLE before each "
    "capture) and the ADCS attitude in each image's metadata, with the picam's "
    "fitted lens. Magnetic latitudes (dashed) are an IGRF 2025 dipole's. Night "
    "images are projected onto the aurora's layer, "
    f"{image_map.AURORA_HEIGHT_M / 1000:g} km up (or the ground, with Night on "
    "ground); day images onto the ground. Expect them a few degrees (tens of "
    "km) off, from the ADCS's attitude estimate. The polar maps are polar "
    "stereographic (EPSG:3413 / EPSG:3031), so the auroral oval keeps its shape."
)


def _tiles_url() -> str:
    key = os.environ.get(CARTO_API_KEY_ENV)
    return f"{_TILES}?{urlencode({'key': key})}" if key else _TILES


def _new_map(box: ui.element, projection: str, lines: ui.select) -> ui.leaflet:
    """A fresh map in `box` for one of `image_map.PROJECTIONS` (a Leaflet
    map's CRS is fixed once it's made)."""
    box.clear()
    with box:
        if projection not in _GIBS_EPSG:
            leaflet = ui.leaflet(center=(62.0, -90.0), zoom=3).classes("w-full h-full")
            leaflet.clear_layers()
            leaflet.tile_layer(
                url_template=_tiles_url(),
                options={"attribution": _TILES_ATTRIBUTION, "maxZoom": 12},
            )
            _add_grid_lines(leaflet, projection, lines)
            return leaflet
        # Map units are metres from the pole, as [northing, easting].
        leaflet = ui.leaflet(
            center=(0.0, 0.0),
            zoom=0,
            options={"crs": "cts1-polar", "minZoom": 0, "maxZoom": 8},
            additional_resources=[image_map.POLAR_CRS_JS_PATH],
        ).classes("w-full h-full")
        leaflet.clear_layers()
        edge = image_map.POLAR_HALF_EXTENT_M
        for i, (layer, tms, ext, deepest) in enumerate(_GIBS_LAYERS):
            leaflet.tile_layer(
                url_template=_GIBS.format(
                    epsg=_GIBS_EPSG[projection], layer=layer, tms=tms, ext=ext
                ),
                options={
                    "tileSize": 512,
                    "maxNativeZoom": deepest,
                    "maxZoom": 8,
                    "noWrap": True,
                    "bounds": [[-edge, -edge], [edge, edge]],
                    "className": "cts1-dim" if i == 0 else "",
                    "attribution": _GIBS_ATTRIBUTION if i == 0 else "",
                },
            )
        _add_grid_lines(leaflet, projection, lines)
        return leaflet


# The grids: (name, pole, Leaflet polyline style), and their lines to choose
# from, as "<grid> <axis>".
_GRIDS = {
    "magnetic": (
        "Magnetic",
        image_map.DIPOLE_POLE_LAT_LON_DEG,
        {"color": "#e040fb", "weight": 1, "opacity": 0.6, "dashArray": "4 4"},
    ),
    "geographic": (
        "Geographic",
        image_map.GEOGRAPHIC_POLE_LAT_LON_DEG,
        {"color": "#9e9e9e", "weight": 1, "opacity": 0.5},
    ),
}
_AXES = {"lat": "latitude", "lon": "longitude"}
_LINE_CHOICES = {
    f"{grid} {axis}": f"{name} {word}"
    for grid, (name, _, _) in _GRIDS.items()
    for axis, word in _AXES.items()
}


def _add_grid_lines(leaflet: ui.leaflet, projection: str, lines: ui.select) -> None:
    """The grid lines chosen in `lines`, labelled on hover: more of them as
    the map zooms in, around wherever it's looking."""
    shown: dict[tuple[str, str, int], Layer] = {}

    # Run once the map is up in the browser (layer methods are dropped before).
    def update() -> None:
        if leaflet.is_deleted:  # replaced by a change of projection
            return
        choices: list[str] = lines.value or []
        chosen = {(c.split()[0], c.split()[1]) for c in choices}
        grids = sorted({grid for grid, _ in chosen})
        wanted = {
            (grid, axis, value)
            for grid in grids
            for axis, value in image_map.lines_in_view(
                projection, leaflet.center, leaflet.zoom, _GRIDS[grid][1]
            )
            if (grid, axis) in chosen
        }
        for key in shown.keys() - wanted:
            leaflet.remove_layer(shown.pop(key))
        for grid in grids:
            name, pole, style = _GRIDS[grid]
            new = sorted((a, v) for g, a, v in wanted - shown.keys() if g == grid)
            for (axis, value), segments in image_map.grid_lines(projection, new, pole):
                line = leaflet.generic_layer(name="polyline", args=[segments, style])
                line.run_method(
                    "bindTooltip",
                    f"{name} {_AXES[axis]} {value}\N{DEGREE SIGN}",
                    {"sticky": True},
                )
                shown[grid, axis, value] = line

    leaflet.on("init", update)
    leaflet.on("map-moveend", update)  # zooming ends with one too
    lines.on_value_change(update)


def _label(row: dict[str, Any]) -> str:
    when = row["file_timestamp"].astimezone(UTC)
    layer = "aurora layer" if row["height_m"] else "ground"
    name = row["file_path"].rsplit("/", 1)[-1]
    return f"{when:%Y-%m-%d %H:%M:%S} UTC -- {name} ({layer})"


def _popup(row: dict[str, Any]) -> str:
    """What clicking an image on the map shows about it."""
    when = row["file_timestamp"].astimezone(UTC)
    name = row["file_path"].rsplit("/", 1)[-1]
    layer = "the aurora layer" if row["height_m"] else "the ground"
    nadir = (
        "<br>No ADCS attitude: assumed straight down." if row["assumed_nadir"] else ""
    )
    return (
        f"<b>{when:%Y-%m-%d %H:%M:%S} UTC</b><br>"
        f'<span title="{html.escape(row["file_path"])}">{html.escape(name)}</span><br>'
        f"Projected onto {layer}.{nadir}<br>"
        f'<a href="{html.escape(file_page_url(row["file_key"]))}">File details</a>'
    )


def _bounds(row: dict[str, Any]) -> list[list[float]]:
    south, west, north, east = row["bounds"]
    return [[south, west], [north, east]]


def _fit(leaflet: ui.leaflet, bounds: list[list[float]]) -> None:
    leaflet.run_map_method("fitBounds", bounds)  # pyright: ignore[reportUnknownMemberType]


@ui.refreshable
def _image_list(placed: list[dict[str, Any]] | None, page: _ImageMap | None) -> None:
    if placed is None or page is None:
        ui.spinner()
        return
    ui.label(f"{plural(len(placed), 'image')} placed.").classes(
        "text-caption text-grey"
    )
    if not placed:
        ui.label(
            "No images on this map match -- an image needs a capture time and "
            "a TLE from before it, and on a polar map to be in its hemisphere."
        ).classes("text-sm")
    with ui.column().classes("w-full gap-1 max-h-[70vh] overflow-auto"):
        for row in reversed(placed):  # newest first
            key = row["file_key"]
            with ui.row().classes("w-full items-center gap-1 no-wrap"):
                ui.checkbox(
                    value=key not in page.hidden,
                    on_change=lambda e, key=key: page.show(key, shown=bool(e.value)),
                ).props("dense").tooltip("Show it on the map")
                ui.button(
                    icon="center_focus_strong",
                    on_click=partial(_fit, page.leaflet, _bounds(row)),
                ).props("flat round dense").tooltip("Zoom to it")
                ui.link(_label(row), file_page_url(key)).classes(
                    "text-xs break-all"
                ).tooltip(row["file_path"])
                if row["assumed_nadir"]:
                    ui.icon("help_outline", size="xs").tooltip(
                        "No ADCS attitude in its metadata: assumed straight down."
                    )


@dataclass
class _ImageMap:
    data_dir: Path
    map_box: ui.element
    leaflet: ui.leaflet
    projection: ui.select
    start: ui.input
    end: ui.input
    lighting: ui.select
    complete_only: ui.switch
    enhance: ui.switch
    night_on_ground: ui.switch
    opacity: ui.slider
    lines: ui.select
    images: pl.DataFrame | None = None
    overlays: dict[str, Layer] = field(default_factory=dict[str, "Layer"])
    # Unchecked in the list: kept on the map (so the stacking order holds)
    # but transparent, through redraws and projection changes.
    hidden: set[str] = field(default_factory=set[str])

    def _opacity(self, key: str) -> float:
        return 0.0 if key in self.hidden else float(self.opacity.value or 0)

    def _placed(self) -> list[dict[str, Any]]:
        if self.images is None or self.images.is_empty():
            return []
        shown = downlinked_files.filter_gallery_images(
            self.images,
            self.lighting.value,
            complete_only=bool(self.complete_only.value),
            **time_range(self.start, self.end),
        ).sort("file_timestamp")
        return image_map.load_map_images(
            self.data_dir,
            shown,
            self.projection.value,
            night_on_ground=bool(self.night_on_ground.value),
        )

    async def redraw(self) -> None:
        placed = await run.io_bound(self._placed) or []
        await self.leaflet.initialized()  # or bindPopup is dropped
        for layer in self.overlays.values():
            self.leaflet.remove_layer(layer)
        # Oldest first, so the newest is drawn on top.
        self.overlays = {
            row["file_key"]: self.leaflet.image_overlay(
                url=image_map.image_map_overlay_url(
                    row["file_key"],
                    enhance=bool(self.enhance.value),
                    projection=self.projection.value,
                    night_on_ground=bool(self.night_on_ground.value),
                ),
                bounds=_bounds(row),
                options={
                    "opacity": self._opacity(row["file_key"]),
                    "interactive": True,
                },
            )
            for row in placed
        }
        # shortcut: an unchecked (transparent) image still takes the click, and
        # shows its own info; drop it from the map if that confuses people.
        for row in placed:
            self.overlays[row["file_key"]].run_method("bindPopup", _popup(row))
        _image_list.refresh(placed, self)

    async def change_projection(self) -> None:
        self.leaflet = _new_map(self.map_box, self.projection.value, self.lines)
        self.overlays = {}  # went with the old map
        await self.redraw()

    async def reload(self) -> None:
        self.images = await run.io_bound(
            downlinked_files.load_gallery_images, self.data_dir
        )
        await self.redraw()

    def set_opacity(self) -> None:
        for key, layer in self.overlays.items():
            layer.run_method("setOpacity", self._opacity(key))

    def show(self, key: str, *, shown: bool) -> None:
        (self.hidden.discard if shown else self.hidden.add)(key)
        if layer := self.overlays.get(key):
            layer.run_method("setOpacity", self._opacity(key))


def build_image_map_page(data_dir: Path) -> None:
    """Every dated camera image, projected onto a map."""
    ui.add_css(_DIM_CSS)
    with page_shell():
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Image Map").classes("text-2xl font-bold")
            with ui.row().classes("items-center gap-2"):
                # `page` is made below, once every control exists.
                start, end = time_range_inputs(lambda: page.redraw())  # noqa: PLW0108
                projection = ui.select(
                    _PROJECTIONS, value=next(iter(_PROJECTIONS)), label="Map"
                ).classes("w-40")
                lighting = ui.select(
                    # Unknown lighting means no capture time or TLE: not mappable.
                    [k for k in downlinked_files.GALLERY_LIGHTING if k != "Unknown"],
                    value="Night",
                    label="Day/night",
                ).classes("w-32")
                complete_only = ui.switch("Complete only")
                enhance = ui.switch("Enhance contrast", value=True).tooltip(
                    "Stretch the brightness hard, to see aurora and city lights "
                    "in night photos."
                )
                night_on_ground = ui.switch("Night on ground").tooltip(
                    "Put night images on the ground, where city lights line up "
                    "with the map, rather than the aurora's layer 110 km up."
                )
                ui.label("Opacity").classes("text-sm")
                opacity = ui.slider(min=0, max=1, step=0.05, value=0.9).classes("w-28")
                lines = ui.select(
                    _LINE_CHOICES,
                    value=["magnetic lat"],
                    multiple=True,
                    label="Lines",
                ).classes("w-56")
                refresh = ui.button("Refresh", icon="refresh")
        ui.label(_ABOUT).classes("text-caption text-grey")
        with ui.row().classes("w-full no-wrap gap-4 items-start"):
            map_box = ui.element("div").classes("grow h-[75vh]")
            leaflet = _new_map(map_box, projection.value, lines)
            with ui.card().classes("w-96 shrink-0"):
                ui.label("Images").classes("font-bold")
                _image_list(None, None)

    page = _ImageMap(
        data_dir,
        map_box,
        leaflet,
        projection,
        start,
        end,
        lighting,
        complete_only,
        enhance,
        night_on_ground,
        opacity,
        lines,
    )
    projection.on_value_change(page.change_projection)
    for control in (lighting, complete_only, enhance, night_on_ground):
        control.on_value_change(page.redraw)
    opacity.on_value_change(page.set_opacity)
    refresh.on_click(page.reload)
    ui.timer(0, page.reload, once=True)
