"""The "Time Series" page: build your own charts over any time window.

A searchable Fields pane on the left lists every plottable field -- beacon
fields, and every column of every pipeline table with a timestamp -- by
source. Clicking one adds it to the selected chart; add as many charts as
you like. A chart's numeric fields are overlaid on one plot (click a field's
chip to move it to a right-hand y-axis); category fields (enums, strings,
bools) each get their own strip under it. The Presets menu swaps in a
themed set of charts (thermal, uplink, power...), and the Fields pane can
show just the useful fields or all of them.

Beacons are placed by their onboard clock (see `data.BEACON_TIME_COLUMN`),
deduplicated the same way the Beacon Data page does; every other table by
its `TableSpec.time_column`.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = [
    "VALID_RANGES",
    "build_time_series_page",
    "field_options",
    "field_tree_nodes",
    "is_useful",
    "load_fields",
    "load_series",
    "plottable_columns",
    "resolve_preset",
]

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import polars as pl
from nicegui import run, ui

from . import data as beacon_data
from .beacon_stats_page import _chart_with_fullscreen_button
from .charts import BEACON_CHART_GROUPS, ChartSpec, chart_option
from .export_page import RANGE_INPUT_MASK, RANGE_INPUT_PLACEHOLDER, _parse_range_input
from .export_tables import TABLE_SPECS, TableSpec, non_null_columns
from .layout import page_shell

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from nicegui import events

BEACON = "beacon"
_EVERYTHING_DECODED = next(s for s in TABLE_SPECS if s.key == "everything_decoded")
_TIME = beacon_data.BEACON_TIME_COLUMN

# Source name -> table; None means beacons.
SOURCES: dict[str, TableSpec | None] = {
    BEACON: None,
    **{s.key: s for s in TABLE_SPECS if s.time_column is not None},
}
# Separates source from column in a field name, e.g. "beacon: eps_mode".
_SEP = ": "

# shortcut: evenly thins rows past this so the browser stays responsive,
# which can hide short spikes; switch to per-bucket min/max if that matters.
MAX_POINTS_PER_SOURCE = 100_000

_CATEGORICAL_DTYPES = (pl.String, pl.Boolean, pl.Enum, pl.Categorical)

# Time window toggle: label -> lookback, None = all time. "Custom" shows
# start/end inputs instead.
WINDOW_PRESETS: dict[str, timedelta | None] = {
    "6h": timedelta(hours=6),
    "24h": timedelta(hours=24),
    "3d": timedelta(days=3),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
    "All": None,
}
CUSTOM = "Custom"

# A chart in a preset: (fields, the subset of them on the right-hand axis).
_PresetChart = tuple[list[str], list[str]]


def _b(*columns: str) -> list[str]:
    return [f"{BEACON}{_SEP}{c}" for c in columns]


# Presets menu: name -> its charts, top to bottom. Fields missing from the
# data are skipped (see `resolve_preset`).
CHART_PRESETS: dict[str, list[_PresetChart]] = {
    "Thermal": [
        (
            [
                *_b(
                    "obc_temperature_C",
                    "eps_battery_temperature_0_C",
                    "eps_battery_temperature_1_C",
                    "mpi_last_temperature_C",
                ),
                "mpi_frames: board_temperature_c",
            ],
            [],
        ),
        # Sunlight context: solar input, and the ADCS's own sun/eclipse call.
        (_b("eps_total_avg_pcu_power_input_W"), []),
        (_b("adcs_sun_above_local_horizon"), []),
    ],
    "Telecommand Uplink": [
        (
            _b("pending_queued_tcmd_count", "total_tcmd_queued_count"),
            _b("total_tcmd_queued_count"),
        ),
        (_b("distinct_tcmds_pending"), []),
        (_b("duration_since_last_uplink_ms"), []),
        (["reassembled_tcmd_responses: tcmd_response_code"], []),
        (["reassembled_tcmd_responses: tcmd_duration_ms"], []),
    ],
    "Power": [
        (_b("eps_battery_voltage_V", "eps_battery_percent"), _b("eps_battery_percent")),
        (
            _b(
                "eps_total_avg_pcu_power_input_W",
                "eps_total_avg_power_distributed_W",
                "eps_total_avg_net_battery_power_W",
            ),
            [],
        ),
        (_b("adcs_total_power_consumed_W", "gnss_power_consumed_W"), []),
        (_b("eps_mode"), []),
    ],
    "Attitude (ADCS)": [
        (
            _b(
                "adcs_estimated_roll_angle_deg",
                "adcs_estimated_pitch_angle_deg",
                "adcs_estimated_yaw_angle_deg",
            ),
            [],
        ),
        (
            _b(
                "adcs_estimated_rate_x_deg_per_sec",
                "adcs_estimated_rate_y_deg_per_sec",
                "adcs_estimated_rate_z_deg_per_sec",
            ),
            [],
        ),
        (
            _b(
                "adcs_wheel_speed_x_rpm",
                "adcs_wheel_speed_y_rpm",
                "adcs_wheel_speed_z_rpm",
            ),
            [],
        ),
        (_b("adcs_pointing_error_deg"), []),
        (_b("adcs_control_mode"), []),
    ],
    "Orbit": [
        (["tle_history: altitude_km", "tle_history: bstar"], ["tle_history: bstar"]),
        (
            [
                "everything_decoded: gnss_latitude_deg",
                "everything_decoded: gnss_longitude_deg",
            ],
            [],
        ),
        (["everything_decoded: gnss_num_svs_tracked"], []),
    ],
    "Reboots & Health": [
        (_b("uptime_sec", "eps_uptime_sec"), []),
        (_b("reboot_reason"), []),
        (_b("eps_reset_cause"), []),
        (["satellite_events_from_beacons: event_type"], []),
        (_b("eps_total_fault_count"), []),
    ],
}

# Beacon columns hidden from the "Useful" field list: raw bytes, IDs and
# lineage, not telemetry.
_BEACON_NOISE = frozenset(
    {
        "bulk_downlink_file_path_sha256_prefix",
        "csp_crc_source",
        "csp_header_hex",
        "data_hex",
        "data_length_bytes",
        "decoders",
        "end_version_number",
        "observation_ids",
        "packet_count",
        "packet_id",
        "received_at_source",
        "satellite_name",
        "sources",
        "unix_epoch_time_ms",
    }
)
# Non-beacon fields shown under "Useful" (on top of every preset field).
_USEFUL_EXTRAS = frozenset(
    {
        "everything_decoded: gnss_height_above_ellipsoid_km",
        "mpi_frames: inner_dome_voltage_v",
        "reassembled_tcmd_responses: is_complete",
        "tle_history: eccentricity",
        "tle_history: inclination",
        "tle_history: mean_motion",
        "tx_outages: gap_duration_ms",
        "tx_outages: missed_observation_count",
    }
)
_PRESET_FIELDS = frozenset(
    f for charts in CHART_PRESETS.values() for fields, _ in charts for f in fields
)
FIELD_FILTERS = ("Useful", "All")

# Field -> (valid_min, valid_max): values outside are sentinel reports, not
# readings (e.g. 327.67 °C from basic beacons' battery sensor 0), so they're
# blanked before plotting. Beacon limits come from the Beacon Data page's
# chart specs, so both pages agree.
_MPI_MIN_TEMPERATURE_C = -90.0
VALID_RANGES: dict[str, tuple[float | None, float | None]] = {
    **{
        f"{BEACON}{_SEP}{column}": (spec.valid_min, spec.valid_max)
        for _, specs in BEACON_CHART_GROUPS
        for spec in specs
        if spec.valid_min is not None or spec.valid_max is not None
        for column in spec.columns
    },
    **dict.fromkeys(
        (
            "mpi_frames: board_temperature_c",
            "mpi_frames_cleaned: board_temperature_c",
            "mpi_collections: board_temperature_min_c",
            "mpi_collections: board_temperature_max_c",
        ),
        (_MPI_MIN_TEMPERATURE_C, None),
    ),
}


def _drop_invalid(df: pl.DataFrame) -> pl.DataFrame:
    """Null out `VALID_RANGES` violations in `df`'s field columns."""
    return df.with_columns(
        pl.when(
            pl.lit(value=True) if low is None else pl.col(field) >= low,
            pl.lit(value=True) if high is None else pl.col(field) <= high,
        )
        .then(pl.col(field))
        .alias(field)
        for field, (low, high) in VALID_RANGES.items()
        if field in df.columns
    )


def is_useful(field: str) -> bool:
    """Whether `field` shows under the "Useful" field filter."""
    source, column = field.split(_SEP, 1)
    if source == BEACON:
        return column not in _BEACON_NOISE
    return field in _USEFUL_EXTRAS or field in _PRESET_FIELDS


def resolve_preset(name: str, options: Sequence[str]) -> list[_PresetChart]:
    """`CHART_PRESETS[name]`, keeping only fields in `options` (the data
    present), and dropping charts left with none.
    """
    available = set(options)
    charts = []
    for fields, right in CHART_PRESETS[name]:
        kept = [f for f in fields if f in available]
        if kept:
            charts.append((kept, [f for f in right if f in kept]))
    return charts


def _is_plottable(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() or isinstance(dtype, _CATEGORICAL_DTYPES)


def plottable_columns(spec: TableSpec | None, data_dir: Path) -> list[str]:
    """Columns of the source (`spec`, or beacons if None) that hold a value
    somewhere and can go on a y-axis, sorted by name.
    """
    table = spec or _EVERYTHING_DECODED
    path = data_dir / table.filename
    if not path.exists():
        return []
    schema = pl.scan_parquet(path).collect_schema()
    filled = non_null_columns(
        table, data_dir, None if spec else beacon_data.BEACON_PACKET_TYPES
    )
    skip = {table.time_column, _TIME}
    return sorted(
        name
        for name, dtype in schema.items()
        if name not in skip
        and _is_plottable(dtype)
        and (filled is None or name in filled)
    )


def field_options(data_dir: Path) -> list[str]:
    """Every plottable "source: column" field. Blocking (~1s the first time
    after the pipeline rewrites a table) -- run it via `run.io_bound`.
    """
    return [
        f"{source}{_SEP}{column}"
        for source, spec in SOURCES.items()
        for column in plottable_columns(spec, data_dir)
    ]


def load_series(
    spec: TableSpec | None,
    data_dir: Path,
    columns: Sequence[str],
    *,
    start: datetime | None,
    end: datetime | None,
) -> pl.DataFrame:
    """`BEACON_TIME_COLUMN` (the source's time, renamed so `chart_option`
    can plot it) + `columns`, oldest first, thinned to at most
    `MAX_POINTS_PER_SOURCE` rows.
    """
    if spec is None:
        df = beacon_data.load_beacon_window(
            data_dir / _EVERYTHING_DECODED.filename, since=start, until=end
        )
        if df.is_empty():
            return df
        df = df.select(_TIME, *columns)
    else:
        path = data_dir / spec.filename
        if not path.exists():
            return pl.DataFrame()
        assert spec.time_column is not None
        lf = pl.scan_parquet(path)
        if start is not None:
            lf = lf.filter(pl.col(spec.time_column) >= start)
        if end is not None:
            lf = lf.filter(pl.col(spec.time_column) <= end)
        df = (
            lf.select(pl.col(spec.time_column).alias(_TIME), *columns)
            .drop_nulls(_TIME)
            .sort(_TIME)
            .collect()
        )
    if df.height > MAX_POINTS_PER_SOURCE:
        df = df.gather_every(-(-df.height // MAX_POINTS_PER_SOURCE))
    return df


def load_fields(
    fields: Sequence[str],
    data_dir: Path,
    *,
    start: datetime | None,
    end: datetime | None,
) -> pl.DataFrame:
    """`BEACON_TIME_COLUMN` + one column per "source: column" field (named
    by the field), oldest first, with sentinel values blanked (see
    `VALID_RANGES`). Fields from different sources land on different rows,
    null elsewhere -- `chart_option` skips nulls per series.
    Blocking -- run it via `run.io_bound`.
    """
    by_source: dict[str, list[str]] = {}
    for field in fields:
        source, column = field.split(_SEP, 1)
        by_source.setdefault(source, []).append(column)
    frames = [
        df.rename({c: f"{source}{_SEP}{c}" for c in columns})
        for source, columns in by_source.items()
        if not (
            df := load_series(SOURCES[source], data_dir, columns, start=start, end=end)
        ).is_empty()
    ]
    if not frames:
        return pl.DataFrame()
    return _drop_invalid(pl.concat(frames, how="diagonal").sort(_TIME))


def field_tree_nodes(options: Sequence[str]) -> list[dict[str, Any]]:
    """`options` ("source: column" fields) as `ui.tree` nodes, one
    unselectable parent per source (clicking it just expands it).
    """
    by_source: dict[str, list[str]] = {}
    for field in options:
        by_source.setdefault(field.split(_SEP, 1)[0], []).append(field)
    return [
        {
            "id": source,
            "label": f"{source} ({len(fields)})",
            "selectable": False,
            "children": [{"id": f, "label": f.split(_SEP, 1)[1]} for f in fields],
        }
        for source, fields in by_source.items()
    ]


class _Chart:
    """One user-built chart card: its fields, and the plot(s) drawn from them."""

    def __init__(
        self,
        on_select: Callable[[_Chart], None],
        on_remove: Callable[[_Chart], None],
        reload: Callable[[_Chart], object],
    ) -> None:
        self.fields: list[str] = []
        self.right_axis: set[str] = set()
        self.df = pl.DataFrame()
        self._reload = reload
        with ui.card().classes("w-full cursor-pointer") as self.card:
            with ui.row().classes("w-full items-center gap-1"):
                self.chips = ui.row().classes("grow items-center gap-1")
                ui.button(icon="close", on_click=lambda: on_remove(self)).props(
                    "flat round dense size=sm"
                ).tooltip("Remove chart")
            self.body = ui.column().classes("w-full")
        self.card.on("click", lambda: on_select(self))
        self.draw()

    def set_active(self, active: bool) -> None:  # noqa: FBT001
        if active:
            self.card.classes(add="ring-2 ring-primary")
        else:
            self.card.classes(remove="ring-2 ring-primary")

    async def set_fields(self, fields: list[str], right_axis: list[str]) -> None:
        self.fields = list(fields)
        self.right_axis = set(right_axis)
        await self._reload(self)  # type: ignore[misc]

    async def add(self, field: str) -> None:
        if field not in self.fields:
            self.fields.append(field)
            await self._reload(self)  # type: ignore[misc]

    def _remove_field(self, field: str) -> None:
        self.fields.remove(field)
        self.right_axis.discard(field)
        self.draw()

    def _toggle_axis(self, field: str) -> None:
        self.right_axis ^= {field}
        self.draw()

    def _draw_chips(self) -> None:
        self.chips.clear()
        with self.chips:
            if not self.fields:
                ui.label("Click fields on the left to add them here.").classes(
                    "text-grey text-sm"
                )
            for field in self.fields:
                right = field in self.right_axis
                ui.chip(
                    field,
                    icon="east" if right else None,
                    removable=True,
                    on_click=lambda _, f=field: self._toggle_axis(f),
                    on_value_change=lambda _, f=field: self._remove_field(f),
                ).props("dense outline").tooltip(
                    "On right axis -- click to move left"
                    if right
                    else "Click to move to a right-hand axis"
                )

    def show_loading(self) -> None:
        self.body.clear()
        with self.body:
            ui.spinner(size="lg")

    def draw(self) -> None:
        """Redraw chips and plots from `self.df` (no reloading)."""
        self._draw_chips()
        self.body.clear()
        fields = [f for f in self.fields if f in self.df.columns]
        with self.body:
            if self.fields and not fields:
                ui.label("No data in this time window.").classes("text-grey")
            numeric = [
                f
                for f in fields
                if not isinstance(self.df.schema[f], _CATEGORICAL_DTYPES)
            ]
            specs = [
                ChartSpec(title=f, columns=[f], categorical=True)
                for f in fields
                if f not in numeric
            ]
            if numeric:
                overlay = ChartSpec(
                    title="", columns=numeric, right_axis_columns=list(self.right_axis)
                )
                specs.insert(0, overlay)
            for spec in specs:
                option = chart_option(spec, self.df)
                if option is None:
                    ui.label(f"{', '.join(spec.columns)}: no values.").classes(
                        "text-grey"
                    )
                else:
                    _chart_with_fullscreen_button(option)


async def build_time_series_page(data_dir: Path) -> None:  # noqa: C901, PLR0915
    charts: list[_Chart] = []
    options: list[str] = []  # Every "source: column" field; filled once listed.
    active: list[_Chart] = []  # The chart field clicks go to; 0 or 1 items.
    window: dict[str, str | None] = {"preset": "7d", "start": None, "end": None}

    def _bounds() -> tuple[datetime | None, datetime | None]:
        if window["preset"] == CUSTOM:
            return _parse_range_input(window["start"]), _parse_range_input(
                window["end"]
            )
        delta = WINDOW_PRESETS[window["preset"] or "All"]
        if delta is None:
            return None, None
        # Rounded so repeat loads hit `load_beacon_window`'s cache.
        now = beacon_data.round_down_datetime(datetime.now(UTC), timedelta(minutes=5))
        return now - delta, None

    async def _reload(chart: _Chart) -> None:
        if not chart.fields:
            chart.df = pl.DataFrame()
            chart.draw()
            return
        chart.show_loading()
        start, end = _bounds()
        df = await run.io_bound(
            load_fields, chart.fields, data_dir, start=start, end=end
        )
        if df is None:  # Only when the server's shutting down.
            return
        chart.df = df
        chart.draw()

    async def _reload_all() -> None:
        for chart in charts:
            await _reload(chart)

    def _select(chart: _Chart) -> None:
        if chart not in charts:  # Click bubbled up from its own remove button.
            return
        for c in charts:
            c.set_active(c is chart)
        active[:] = [chart]

    def _add_chart() -> None:
        with canvas:
            chart = _Chart(_select, _remove_chart, _reload)
        charts.append(chart)
        _select(chart)

    def _remove_chart(chart: _Chart) -> None:
        charts.remove(chart)
        chart.card.delete()
        if chart in active:
            active.clear()
            if charts:
                _select(charts[-1])

    async def _on_field_click(e: events.ValueChangeEventArguments) -> None:
        field = e.value
        tree.deselect()  # So clicking the same field again still fires.
        if not field:
            return
        if not active:
            _add_chart()
        await active[0].add(field)

    async def _apply_preset(name: str) -> None:
        while charts:
            _remove_chart(charts[0])
        preset = resolve_preset(name, options)
        if not preset:
            ui.notify(f"No {name} fields in this data.", type="warning")
            _add_chart()
            return
        new: list[_Chart] = []
        for _ in preset:
            _add_chart()
            new.append(charts[-1])
        _select(new[0])
        await asyncio.gather(
            *(
                chart.set_fields(fields, right)
                for chart, (fields, right) in zip(new, preset, strict=True)
            )
        )

    def _show_fields(field_filter: str) -> None:
        shown = [f for f in options if field_filter == "All" or is_useful(f)]
        tree._props["nodes"] = field_tree_nodes(shown)  # noqa: SLF001
        tree.update()

    async def _on_preset(e: events.ValueChangeEventArguments) -> None:
        window["preset"] = e.value
        custom_row.set_visibility(e.value == CUSTOM)
        if e.value != CUSTOM:
            await _reload_all()

    async def _on_custom(key: str, value: str) -> None:
        window[key] = value
        if _parse_range_input(value) is not None or not value:
            await _reload_all()

    with page_shell():
        with ui.row().classes("w-full items-center gap-4"):
            ui.label("Time Series").classes("text-2xl font-bold")
            with (
                ui.button("Presets", icon="dashboard").props(
                    "outline no-caps icon-right=expand_more"
                ) as presets_button,
                ui.menu(),
            ):
                for name in CHART_PRESETS:
                    ui.menu_item(name, on_click=lambda _, n=name: _apply_preset(n))
            presets_button.disable()  # Until the field list has loaded.
            ui.space()
            ui.toggle(
                [*WINDOW_PRESETS, CUSTOM], value=window["preset"], on_change=_on_preset
            ).props("dense no-caps")
        with ui.row().classes("w-full justify-end gap-2") as custom_row:
            for key, label in (("start", "Start (UTC)"), ("end", "End (UTC)")):
                ui.input(
                    label,
                    placeholder=RANGE_INPUT_PLACEHOLDER,
                    on_change=lambda e, k=key: _on_custom(k, e.value or ""),
                ).props(f'mask="{RANGE_INPUT_MASK}" dense debounce=600').classes("w-56")
        custom_row.set_visibility(False)

        with ui.row().classes("w-full gap-4 no-wrap max-md:flex-wrap items-start"):
            with ui.card().classes(
                "w-80 max-md:w-full shrink-0 md:sticky md:top-20 "
                "md:max-h-[calc(100vh-6rem)] overflow-y-auto"
            ):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Fields").classes("text-lg font-bold")
                    field_filter = ui.toggle(
                        list(FIELD_FILTERS),
                        value=FIELD_FILTERS[0],
                        on_change=lambda e: _show_fields(e.value),
                    ).props("dense no-caps size=sm")
                search = (
                    ui.input(placeholder="Search fields...")
                    .props("dense clearable")
                    .classes("w-full")
                )
                with ui.row().classes("items-center gap-2") as loading:
                    ui.spinner()
                    ui.label("Listing fields...").classes("text-grey")
                tree = ui.tree([], on_select=_on_field_click).props("dense")
                search.bind_value_to(tree, "filter")
            with ui.column().classes("grow min-w-0 gap-4"):
                canvas = ui.column().classes("w-full gap-4")
                ui.button("Add chart", icon="add", on_click=_add_chart).props("outline")
        _add_chart()

        options[:] = await run.io_bound(field_options, data_dir) or []
        loading.delete()
        if not options:
            ui.label(f"No pipeline tables found in {data_dir}.").classes("text-warning")
        _show_fields(field_filter.value)
        presets_button.enable()
        # Searching should look inside every source, so expand them as you type.
        search.on_value_change(lambda e: tree.expand() if e.value else None)
