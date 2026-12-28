"""The "Beacon Data" page: recent beacon(s) at a glance, plus line/scatter
charts for every field in the basic and extended (v2-v4 and v5+) beacon
packets, grouped by subsystem.

Beacons are placed in time by their own onboard clock (`utc_time`), not by
when they were received -- see `data.BEACON_TIME_COLUMN`.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["build_beacon_stats_page"]

import contextlib
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path  # noqa: TC003 -- tyro needs this at runtime elsewhere
from typing import TYPE_CHECKING, Any

import polars as pl
from nicegui import run, ui

from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_5_collect_satellite_telemetry import (
    pipeline as step_5_pipeline,
)
from cts1_mo_tools.time_str import age_str, duration_str

from . import data as beacon_data
from . import overpasses
from .attitude_view import AttitudePlayer
from .charts import (
    BEACON_CHART_GROUPS,
    channel_states_option,
    chart_option,
    packet_counts_histogram_option,
    receive_delay_option,
    receive_delay_vs_time_since_sync_option,
)
from .export_page import (
    RANGE_INPUT_FORMAT,
    RANGE_INPUT_MASK,
    RANGE_INPUT_PLACEHOLDER,
    _parse_range_input,
)
from .layout import add_live_times, page_shell
from .overpasses_page import (
    _ROW_CSS,
    _TABLE_CSS,
    DEFAULT_MIN_ELEVATION_DEG,
    _fetch_and_predict,
    _passes_table,
    _Prediction,
)

if TYPE_CHECKING:
    from nicegui import events

    from .charts import ChartSpec

REFRESH_INTERVAL_SEC = 30.0

# The "RAO Overpasses" card shows this many of the latest finished RAO
# passes, found in the last `RECENT_UPLINK_PASSES_LOOKBACK`, then this many
# upcoming ones (or in pass), found in the next `UPCOMING_PASSES_LOOKAHEAD`.
RECENT_UPLINK_PASSES = 3
RECENT_UPLINK_PASSES_LOOKBACK = timedelta(days=2)
UPCOMING_PASSES = 2
UPCOMING_PASSES_LOOKAHEAD = timedelta(days=2)

# How long a chart group's "Loading charts..." indicator waits for the
# browser to finish mounting its charts before giving up and hiding anyway.
CHART_MOUNT_TIMEOUT_SEC = 15.0

# shortcut: evenly thins beacons past this (a bit over 7 days' worth) so a long
# Custom window doesn't crash the page, which can hide short spikes; switch to
# per-bucket min/max if that matters.
MAX_CHART_BEACONS = 30_000

# Bucket width for the "SatNOGS Stats" packet-count histogram.
PACKET_COUNT_WINDOW = timedelta(hours=6)

# Bucket width for the "SatNOGS Stats" receive-delay median chart: about one
# pass per bucket (passes are ~10 min, hours apart).
RECEIVE_DELAY_WINDOW = timedelta(hours=1)

# label -> hours
WINDOW_CHOICES: dict[str, float] = {
    "Last 1h": 1.0,
    "Last 6h": 6.0,
    "Last 24h": 24.0,
    "Last 2d": 24.0 * 2,
    "Last 3d": 24.0 * 3,
    "Last 7d": 24.0 * 7,
}


def _format_uptime(uptime_sec: float | None) -> str:
    """`uptime_sec` as `[Dd] HH:MM:SS` -- the raw seconds count from the
    beacon field isn't something you can read at a glance once the
    satellite's been up for days.
    """
    if uptime_sec is None:
        return "?"
    total = int(uptime_sec)
    days, remainder = divmod(total, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True)
class _LiveData:
    """Everything the 30s-refreshed status widgets render, loaded up front
    by `_load_live_data` so the parquet scans can run off the event loop.
    """

    latest: pl.DataFrame
    latest_extended: pl.DataFrame
    # Or why they couldn't be predicted.
    recent_passes: _Prediction | str
    # From the latest beacon, or filled forward from a recent earlier one.
    friendly_message: tuple[str, datetime] | None


def _load_recent_passes(data_dir: Path) -> _Prediction | str:
    """The last `RECENT_UPLINK_PASSES` finished RAO passes, with their
    uplinked telecommand counts, as on the Overpasses page, then the next
    `UPCOMING_PASSES`.
    """
    now = datetime.now(UTC)
    try:
        prediction = _fetch_and_predict(
            data_dir,
            overpasses.DEFAULT_NORAD_ID,
            overpasses.RAO,
            now - RECENT_UPLINK_PASSES_LOOKBACK,
            now + UPCOMING_PASSES_LOOKAHEAD,
            min_max_elevation_deg=DEFAULT_MIN_ELEVATION_DEG,
            with_plan=False,
        )
    except (OSError, LookupError, ValueError, RuntimeError) as e:
        return f"Couldn't predict passes: {e}"
    pairs = list(zip(prediction.passes, prediction.tcmds, strict=True))
    shown = [(p, t) for p, t in pairs if p.los <= now][-RECENT_UPLINK_PASSES:] + [
        (p, t) for p, t in pairs if p.los > now
    ][:UPCOMING_PASSES]
    return replace(
        prediction, passes=[p for p, _ in shown], tcmds=[t for _, t in shown]
    )


def _load_live_data(data_dir: Path) -> _LiveData:
    """Blocking -- run it via `run.io_bound`."""
    path = data_dir / step_5_pipeline.OUTPUT_FILENAME
    latest = beacon_data.latest_beacons(path, n=1)
    friendly_message = (
        None
        if latest.is_empty()
        else beacon_data.latest_friendly_message(
            path, at=latest[beacon_data.BEACON_TIME_COLUMN][0]
        )
    )
    return _LiveData(
        latest=latest,
        friendly_message=friendly_message,
        latest_extended=beacon_data.latest_beacons(
            path, n=1, packet_types=beacon_data.BEACON_EXTENDED_PACKET_TYPES
        ),
        recent_passes=_load_recent_passes(data_dir),
    )


def _beacon_time_caption(row: dict[str, Any]) -> str:
    """When `row`'s beacon was recorded (onboard clock)."""
    beacon_time = row[beacon_data.BEACON_TIME_COLUMN]
    return f"{beacon_time:%Y-%m-%d %H:%M:%S} UTC ({age_str(beacon_time)})"


def _telecommand_uplinks_card(recent_passes: _Prediction | str) -> None:
    title = "RAO Overpasses"
    if isinstance(recent_passes, str):
        with ui.card().classes("w-full"):
            ui.label(title).classes("text-lg font-bold")
            ui.label(recent_passes).classes("text-negative")
    else:
        _passes_table(recent_passes, None, title=title, compact=True)


def _channel_chips(title: str, states: pl.DataFrame) -> None:
    """One labelled row of on/off chips, from `states`' newest row (see
    `beacon_data.eps_channel_states`). Says so when there's no reading yet.
    """
    with ui.column().classes("gap-1"):
        ui.label(title).classes("text-base font-medium")
        if states.is_empty():
            ui.label("No reading yet.").classes("text-caption text-grey")
            return
        row = states.drop(beacon_data.BEACON_TIME_COLUMN).row(-1, named=True)
        with ui.row().classes("gap-1 flex-wrap"):
            for name, on in row.items():
                ui.chip(
                    name,
                    icon="power" if on else "power_off",
                    color="positive" if on else "grey-4",
                    text_color="white" if on else "grey-8",
                ).props("dense square")


def _power_channels_card(latest: pl.DataFrame, latest_extended: pl.DataFrame) -> None:
    """Which EPS power channels (every beacon) and ADCS components (extended
    beacons only) are currently on -- each from the newest beacon carrying it.
    """
    with ui.card().classes("w-full"):
        ui.label("Power Channels").classes("text-lg font-bold")
        with ui.row().classes("w-full gap-x-8 gap-y-2 flex-wrap"):
            _channel_chips("EPS Channels", beacon_data.eps_channel_states(latest))
            _channel_chips(
                "ADCS Powered", beacon_data.adcs_channel_states(latest_extended)
            )


def _friendly_message_label(
    row: dict[str, Any], friendly_message: tuple[str, datetime] | None
) -> None:
    """The friendly message for `row`'s beacon -- its own, or filled forward
    from the latest earlier beacon carrying one (see
    `beacon_data.latest_friendly_message`), saying so when it is.
    """
    if friendly_message is None:
        return
    message, message_time = friendly_message
    label = ui.label(message).classes("text-sm italic")
    lag = row[beacon_data.BEACON_TIME_COLUMN] - message_time
    if lag > timedelta(0):
        label.tooltip(
            f"From an earlier beacon ({message_time:%Y-%m-%d %H:%M:%S} UTC, "
            f"{duration_str(lag)} before this one)"
        )


def _latest_beacon_card(
    latest: pl.DataFrame,
    friendly_message: tuple[str, datetime] | None,
) -> None:
    with ui.card().classes("w-full"):
        if latest.is_empty():
            ui.label("No beacon packets decoded yet.").classes("text-lg")
            return

        row = latest.to_dicts()[0]
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-0"):
                ui.label(f"Latest beacon -- {row['packet_type']}").classes(
                    "text-xl font-bold"
                )
                ui.label(_beacon_time_caption(row)).classes("text-caption text-grey")
            _friendly_message_label(row, friendly_message)

        stats = [
            ("Satellite", row.get("satellite_name")),
            ("Uptime", _format_uptime(row.get("uptime_sec"))),
            ("Battery", f"{row.get('eps_battery_percent', '?')}%"),
            ("Battery Voltage", f"{row.get('eps_battery_voltage_V', '?')} V"),
            ("OBC Temp", f"{row.get('obc_temperature_C', '?')} °C"),
            ("EPS Mode", row.get("eps_mode")),
            ("OBC State", row.get("cts1_operation_state")),
            ("Total TCMD Count", row.get("total_tcmd_queued_count", "?")),
            ("Pending TCMD Count", row.get("pending_queued_tcmd_count", "?")),
            ("Time Sync Source", row.get("last_time_sync_source")),
            ("RF Switch Control Mode", row.get("active_rf_switch_control_mode")),
        ]
        with ui.row().classes("w-full gap-8 flex-wrap mt-2"):
            for label, value in stats:
                with ui.column().classes("gap-0"):
                    ui.label(label).classes("text-caption text-grey text-uppercase")
                    ui.label(str(value)).classes("text-base font-medium")


def _latest_extended_beacon_card(latest: pl.DataFrame) -> None:
    """The extended-only fields (ADCS, extended EPS/OBC telemetry) only
    show up on extended beacon packets (`BEACON_EXTENDED`, and
    `BEACON_EXTENDED_V5PLUS`, which adds a few more), which are interleaved
    with more frequent `BEACON_BASIC` ones -- so this looks up the latest
    *extended* beacon specifically, rather than reusing whatever
    `_latest_beacon_card` found.
    """
    with ui.card().classes("w-full"):
        ui.label("Latest Extended Beacon").classes("text-lg font-bold")
        if latest.is_empty():
            ui.label("No extended beacon packets decoded yet.").classes(
                "text-caption text-grey"
            )
            return

        row = latest.to_dicts()[0]
        ui.label(f"{row['packet_type']} -- {_beacon_time_caption(row)}").classes(
            "text-caption text-grey"
        )

        stats = [
            ("ADC Battery Voltage", f"{row.get('obc_adc_battery_voltage_V', '?')} V"),
            (
                "ADC Battery Percent",
                f"{row.get('obc_adc_battery_percent', '?')}%",
            ),
            (
                "MEMS Angular Rate Norm",
                f"{row.get('adcs_angular_rate_norm_deg_per_sec', '?')} deg/s",
            ),
            (
                "Angular Rate (x, y, z)",
                f"{row.get('adcs_estimated_rate_x_deg_per_sec', '?')}, "
                f"{row.get('adcs_estimated_rate_y_deg_per_sec', '?')}, "
                f"{row.get('adcs_estimated_rate_z_deg_per_sec', '?')} deg/s",
            ),
            (
                "Attitude (roll, pitch, yaw)",
                f"{row.get('adcs_estimated_roll_angle_deg', '?')}, "
                f"{row.get('adcs_estimated_pitch_angle_deg', '?')}, "
                f"{row.get('adcs_estimated_yaw_angle_deg', '?')} deg",
            ),
            ("ADCS Estimation Mode", row.get("adcs_attitude_estimation_mode")),
            ("ADCS Control Mode", row.get("adcs_control_mode")),
            (
                "Net Battery Power (avg)",
                f"{row.get('eps_total_avg_net_battery_power_W', '?')} W",
            ),
            (
                "Power Distributed (avg)",
                f"{row.get('eps_total_avg_power_distributed_W', '?')} W",
            ),
            ("MPI Last Temp", f"{row.get('mpi_last_temperature_C', '?')} °C"),
            *(
                _v5plus_stats(row)
                if row["packet_type"] == "BEACON_EXTENDED_V5PLUS"
                else []
            ),
        ]
        with ui.row().classes("w-full gap-8 flex-wrap mt-2"):
            for label, value in stats:
                with ui.column().classes("gap-0"):
                    ui.label(label).classes("text-caption text-grey text-uppercase")
                    ui.label(str(value)).classes("text-base font-medium")


def _v5plus_stats(row: dict[str, Any]) -> list[tuple[str, Any]]:
    """The fields only `BEACON_EXTENDED_V5PLUS` packets carry."""
    return [
        (
            "Wheel Speeds (x, y, z)",
            f"{row.get('adcs_wheel_speed_x_rpm', '?')}, "
            f"{row.get('adcs_wheel_speed_y_rpm', '?')}, "
            f"{row.get('adcs_wheel_speed_z_rpm', '?')} RPM",
        ),
        ("Pointing Error", f"{row.get('adcs_pointing_error_deg', '?')} deg"),
        ("ADCS Power", f"{row.get('adcs_total_power_consumed_W', '?')} W"),
        ("GNSS Power", f"{row.get('gnss_power_consumed_W', '?')} W"),
        ("Distinct Pending TCMDs", row.get("distinct_tcmds_pending", "?")),
        (
            "Time Since Time Sync",
            _format_uptime(row.get("duration_since_last_time_sync_sec")),
        ),
    ]


def _open_fullscreen_chart(option: dict[str, Any]) -> None:
    """Show `option` in a maximized dialog. The dialog (and its ECharts
    instance) is built on click and deleted on close, so charts nobody
    enlarges cost nothing extra.
    """
    with (
        ui.dialog().props("maximized") as dialog,
        ui.card().classes("w-full h-full no-wrap"),
    ):
        with ui.row().classes("w-full justify-end"):
            ui.button(icon="close", on_click=dialog.close).props(
                "flat round dense"
            ).tooltip("Close")
        ui.echart(option).classes("w-full grow")
    dialog.on("hide", dialog.delete)
    dialog.open()


def _chart_with_fullscreen_button(option: dict[str, Any]) -> None:
    with ui.element("div").classes("relative w-full"):
        ui.echart(option).classes("h-72")
        ui.button(
            icon="fullscreen", on_click=lambda: _open_fullscreen_chart(option)
        ).props("flat round dense size=sm").classes("absolute top-0 right-0").tooltip(
            "Full screen"
        )


async def _wait_for_charts_mounted(grid: ui.element, count: int) -> None:
    """Resolve once the browser has drawn `count` ECharts canvases inside
    `grid` (or `CHART_MOUNT_TIMEOUT_SEC` passes). Most of a group's open time
    is client-side -- loading the ECharts bundle and mounting each instance --
    so the server finishing its part says nothing about when the charts
    actually show up.
    """
    js = f"""new Promise((resolve) => {{
        const start = performance.now();
        const tick = () => {{
            const el = getHtmlElement({grid.id});
            if (!el || el.querySelectorAll("canvas").length >= {count}
                || performance.now() - start > {CHART_MOUNT_TIMEOUT_SEC * 1000}) {{
                resolve(true);
            }} else {{
                requestAnimationFrame(tick);
            }}
        }};
        tick();
    }})"""
    with contextlib.suppress(TimeoutError):
        await ui.run_javascript(js, timeout=CHART_MOUNT_TIMEOUT_SEC + 1)


def _filesystem_readout(telemetry_path: Path) -> str | None:
    """The latest filesystem usage reading ever received, whatever the chart
    window: there are only a few a day at most."""
    readings = beacon_data.load_filesystem_stats(telemetry_path)
    if readings.is_empty():
        return None
    row = readings.drop_nulls("fs_used_percent").tail(1).to_dicts()
    if not row:
        return None
    return f"Latest: {row[0]['fs_used_percent']:.2f}% used at " + _beacon_time_caption(
        row[0]
    )


def _render_chart_group(
    title: str, options: list[dict[str, Any]], *, readout: str | None = None
) -> None:
    """One collapsible chart group, with charts mounted lazily on first expand,
    under `readout` (shown even with no charts to go with it).

    An `ui.echart` is a real ECharts instance in the browser (its own canvas,
    its own render loop) -- mounting all ~47 of them up front, even behind a
    collapsed (but still-present) panel, is what makes the page laggy. Only
    building a group's charts the first time its panel is actually opened
    keeps the initial page (and every later re-render) down to whatever the
    user currently has expanded. That first open can take a moment, so a
    loading indicator stays up until the browser has actually drawn them.
    """
    if not options and readout is None:
        return

    built = not options

    async def _on_toggle(e: events.ValueChangeEventArguments) -> None:
        nonlocal built
        if not e.value or built:
            return
        built = True
        with container:
            with ui.row().classes("w-full items-center gap-2 p-2") as loading:
                ui.spinner(size="md")
                ui.label("Loading charts...").classes("text-grey")
            with ui.grid(columns="repeat(auto-fit, minmax(420px, 1fr))").classes(
                "w-full gap-4 p-2"
            ) as grid:
                for option in options:
                    _chart_with_fullscreen_button(option)
        try:
            await _wait_for_charts_mounted(grid, len(options))
        finally:
            loading.delete()

    with ui.expansion(title, value=False, on_value_change=_on_toggle).classes(
        "w-full border rounded"
    ):
        if readout is not None:
            ui.label(readout).classes("text-base font-medium p-2")
        container = ui.column().classes("w-full")


def _chart_groups(
    data_dir: Path, *, since: datetime | None, until: datetime | None = None
) -> None:
    telemetry_path = data_dir / step_5_pipeline.OUTPUT_FILENAME
    all_beacons = beacon_data.load_beacon_window(
        telemetry_path, since=since, until=until
    )
    beacons = beacon_data.thin_rows(all_beacons, MAX_CHART_BEACONS)
    if beacons.height < all_beacons.height:
        ui.label(
            f"Charts show an evenly spaced {beacons.height:,} of the "
            f"{all_beacons.height:,} beacons in this window, so short events may "
            "be missing. Pick a shorter window to see every beacon."
        ).classes("text-warning")
    packet_counts = beacon_data.load_packet_counts_per_window(
        data_dir / step_3_pipeline.OUTPUT_FILENAME,
        since=since,
        until=until,
        every=PACKET_COUNT_WINDOW,
    )

    power_channels = [
        option
        for title, states in (
            ("EPS Power Channels", beacon_data.eps_channel_states(beacons)),
            ("ADCS Powered", beacon_data.adcs_channel_states(beacons)),
        )
        if (option := channel_states_option(states, title=title)) is not None
    ]
    _render_chart_group("Power Channels", power_channels)

    # Their own rows: each chart only plots the rows with a value.
    charted = pl.concat(
        [
            beacons,
            beacon_data.load_filesystem_stats(telemetry_path, since=since, until=until),
        ],
        how="diagonal",
    )
    for title, specs in BEACON_CHART_GROUPS:
        _render_chart_group(
            title,
            _chart_options(specs, charted),
            readout=_filesystem_readout(telemetry_path)
            if title == "OBC Filesystem"
            else None,
        )

    # Right after the loop, so it sits with the ADCS groups that end it.
    adcs_errors = channel_states_option(
        beacon_data.adcs_error_states(beacons),
        title="ADCS Errors & Overcurrents Seen in Window",
        alert=True,
    )
    _render_chart_group("ADCS Errors", [adcs_errors] if adcs_errors else [])

    histogram = packet_counts_histogram_option(
        packet_counts, title="Packets Received per 6h Window, by Packet Type"
    )
    receive_delay = receive_delay_option(
        beacon_data.beacon_receive_delay_medians(
            all_beacons, every=RECEIVE_DELAY_WINDOW
        ),
        title="Satellite Clock Correction (received_at - utc_time), 1h Median",
    )
    receive_delay_vs_sync = receive_delay_vs_time_since_sync_option(
        beacon_data.v5plus_receive_delay_vs_time_since_sync(beacons),
        title="Satellite Clock Correction vs. Time Since Sync (v5+ Beacons)",
    )
    _render_chart_group(
        "SatNOGS Stats",
        [
            option
            for option in (histogram, receive_delay, receive_delay_vs_sync)
            if option is not None
        ],
    )


def _chart_options(specs: list[ChartSpec], df: pl.DataFrame) -> list[dict[str, Any]]:
    return [option for spec in specs if (option := chart_option(spec, df)) is not None]


# Chart-window option showing start/end inputs. Not in `WINDOW_CHOICES`,
# which the attitude player shares.
CUSTOM_WINDOW = "Custom"


def _chart_bounds(state: dict[str, Any]) -> tuple[datetime | None, datetime | None]:
    """(since, until) for the chart window `state` describes: the Custom
    start/end (either may be open-ended), or the last `state["hours"]`.
    """
    if state["window"] == CUSTOM_WINDOW:
        return _parse_range_input(state["start"]), _parse_range_input(state["end"])
    # Rounded so repeat loads within 5 minutes hit the loaders' cache.
    now = beacon_data.round_down_datetime(datetime.now(UTC), timedelta(minutes=5))
    return now - timedelta(hours=state["hours"]), None


def _window_label_for_hours(hours: float) -> str:
    for label, value in WINDOW_CHOICES.items():
        if value == hours:
            return label
    return "Last 24h"


def build_beacon_stats_page(data_dir: Path, hours: float) -> None:
    telemetry_path = data_dir / step_5_pipeline.OUTPUT_FILENAME
    state: dict[str, Any] = {
        "window": _window_label_for_hours(hours),
        "hours": hours,
        "start": None,
        "end": None,
    }

    # Split in two so the 30s auto-refresh only ever touches the cheap,
    # DOM-only status widgets -- the chart section (the expensive part,
    # once panels are open) is left alone unless the user changes the chart
    # window. Tearing down and remounting ~47 ECharts instances every 30s
    # regardless of what's open was the main source of lag.
    @ui.refreshable
    def live_status(live: _LiveData) -> None:
        if live.latest.is_empty():
            ui.label(
                f"No beacon packets found at {telemetry_path}. Run the "
                "pipeline (steps 0-5) first."
            ).classes("text-lg text-warning")
            return
        _latest_beacon_card(live.latest, live.friendly_message)
        _latest_extended_beacon_card(live.latest_extended)
        _telecommand_uplinks_card(live.recent_passes)
        _power_channels_card(live.latest, live.latest_extended)

    @ui.refreshable
    def chart_section() -> None:
        since, until = _chart_bounds(state)
        _chart_groups(data_dir, since=since, until=until)

    def _on_window_change(label: str) -> None:
        if label == CUSTOM_WINDOW:
            # Start from the window being shown, rather than empty boxes.
            now = datetime.now(UTC)
            start_input.value = (now - timedelta(hours=state["hours"])).strftime(
                RANGE_INPUT_FORMAT
            )
            end_input.value = now.strftime(RANGE_INPUT_FORMAT)
        else:
            state["hours"] = WINDOW_CHOICES[label]
        state["window"] = label
        custom_inputs.set_visibility(label == CUSTOM_WINDOW)
        chart_section.refresh()

    def _on_custom_change(key: str, value: str | None) -> None:
        state[key] = value
        # Wait for a complete timestamp (or a cleared box: open-ended).
        if state["window"] == CUSTOM_WINDOW and (
            not value or _parse_range_input(value) is not None
        ):
            chart_section.refresh()

    ui.add_css(_ROW_CSS + _TABLE_CSS)
    add_live_times()
    with page_shell():
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Beacon Data").classes("text-2xl font-bold")
            with ui.row().classes("items-center gap-4"):
                with ui.row().classes("items-center gap-2") as custom_inputs:
                    start_input, end_input = (
                        ui.input(
                            label,
                            placeholder=RANGE_INPUT_PLACEHOLDER,
                            on_change=lambda e, k=key: _on_custom_change(k, e.value),
                        )
                        .props(f'mask="{RANGE_INPUT_MASK}" dense debounce=600')
                        .classes("w-48")
                        for key, label in (
                            ("start", "Start (UTC)"),
                            ("end", "End (UTC)"),
                        )
                    )
                custom_inputs.set_visibility(False)
                ui.select(
                    [*WINDOW_CHOICES, CUSTOM_WINDOW],
                    value=state["window"],
                    label="Chart window",
                    on_change=lambda e: _on_window_change(e.value),
                ).classes("w-40")
        initial_live = _load_live_data(data_dir)
        live_status(initial_live)
        # Not a refreshable: the 3D scene is built once and re-posed in
        # place, so the 30s refresh doesn't remount WebGL, reset the user's
        # camera, or interrupt playback.
        attitude_player = AttitudePlayer(
            telemetry_path,
            WINDOW_CHOICES,
            "Last 24h",
            lambda t: f"{t:%Y-%m-%d %H:%M:%S} UTC ({age_str(t)})",
        )
        chart_section()

    async def _refresh_live() -> None:
        # Load in a thread, then rebuild synchronously -- see
        # `pipeline_status_page.build_pipeline_status_page._reload`.
        live = await run.io_bound(_load_live_data, data_dir)
        if live is None:  # Only when the server's shutting down.
            return
        live_status.refresh(live)
        await attitude_player.reload_async()

    ui.timer(REFRESH_INTERVAL_SEC, _refresh_live)
