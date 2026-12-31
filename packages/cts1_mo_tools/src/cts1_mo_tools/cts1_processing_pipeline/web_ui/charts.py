"""Field groupings + ECharts option builders for beacon telemetry.

Every chart is a line series with (small) symbols shown, which reads as both
a line graph (trend over time) and a scatter graph (each received beacon is a
visible dot) at once -- one widget satisfies both without duplicating charts.
Fields whose decoded value is a category label (an enum string, or a bool)
get a category y-axis instead of a numeric one, since they aren't really
"a number over time".
"""

from __future__ import annotations

__all__ = [
    "BEACON_CHART_GROUPS",
    "ChartSpec",
    "channel_states_option",
    "chart_option",
    "collection_timeline_option",
    "packet_counts_histogram_option",
    "receive_delay_option",
    "receive_delay_vs_time_since_sync_option",
]

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl

from cts1_mo_tools.cts1_decode_satnogs_packets import (
    PACKET_TYPE_ENUM,
    TIME_SYNC_SOURCE_MAP,
)

from .data import BEACON_TIME_COLUMN, COARSE_SUN_SENSORS

if TYPE_CHECKING:
    from collections.abc import Sequence

# Palette shared across every multi-series chart on the page.
_SERIES_COLORS = [
    "#5B8FF9",
    "#5AD8A6",
    "#F6BD16",
    "#E8684A",
    "#6DC8EC",
    "#9270CA",
    "#FF9D4D",
    "#269A99",
]


@dataclass(frozen=True, slots=True)
class ChartSpec:
    """One chart: one or more columns plotted against the beacon's own
    onboard-clock time (`BEACON_TIME_COLUMN`).
    """

    title: str
    columns: list[str]
    unit: str = ""
    categorical: bool = False
    labels: list[str] = field(default_factory=list[str])
    # Plotted on a second y-axis on the right (subset of `columns`).
    right_axis_columns: list[str] = field(default_factory=list[str])
    # Values outside [valid_min, valid_max] are sentinel reports, not real
    # readings -- they're dropped from the chart only (exports keep them),
    # since one sentinel point flattens the rest of the graph.
    valid_min: float | None = None
    valid_max: float | None = None

    def series_label(self, column: str) -> str:
        # Look up by position in `columns`, not in whichever subset of them a
        # given frame has: e.g. v2-v4 beacons lack the v5+ `ch4` columns.
        if self.labels:
            return self.labels[self.columns.index(column)]
        return column


# Series with at most this many points get bigger dots.
_SPARSE_POINTS = 50

# `channel_states_option` marks: a saturated green for "on", drawn taller than
# the faint grey "off" marks, so the "on" spans stand out sharply.
_CHANNEL_ON_COLOR = "#15A34A"
_CHANNEL_OFF_COLOR = "#E0E0E0"
# ...and red instead, when "on" means something's wrong (`alert=True`).
_CHANNEL_ALERT_COLOR = "#DC2626"


# -- Beacon telemetry (BEACON_BASIC / BEACON_EXTENDED / _V5PLUS rows only) ---
# Fields only some beacon types carry are simply null (and so not plotted) on
# the others.

BEACON_CHART_GROUPS: list[tuple[str, list[ChartSpec]]] = [
    (
        "Identity & Timing",
        [
            ChartSpec("Uptime", ["uptime_sec"], unit="s"),
            ChartSpec(
                "Time Since Last Uplink", ["duration_since_last_uplink_ms"], unit="ms"
            ),
            ChartSpec(
                "Beacon Count Since Boot", ["total_beacon_count_since_boot"], unit=""
            ),
            ChartSpec(
                "Telecommand Queue",
                [
                    "total_tcmd_queued_count",
                    "pending_queued_tcmd_count",
                    "distinct_tcmds_pending",
                ],
                unit="",
                labels=["total queued", "pending", "distinct pending"],
                right_axis_columns=[
                    "pending_queued_tcmd_count",
                    "distinct_tcmds_pending",
                ],
            ),
            ChartSpec("Time Sync Source", ["last_time_sync_source"], categorical=True),
            ChartSpec(
                "Time Since Last Time Sync",
                ["duration_since_last_time_sync_sec"],
                unit="s",
            ),
            ChartSpec("Packet Type", ["packet_type"], categorical=True),
            ChartSpec(
                "Stored (Replayed) Beacon", ["is_stored_beacon"], categorical=True
            ),
        ],
    ),
    (
        "OBC",
        [
            ChartSpec("OBC Temperature", ["obc_temperature_C"], unit="°C"),
            ChartSpec(
                "OBC Active Oscillator",
                ["obc_active_oscillator_MHz"],
                unit="MHz",
            ),
            ChartSpec("Reboot Reason", ["reboot_reason"], categorical=True),
        ],
    ),
    (
        "OBC Filesystem",
        [
            # Not in beacons: see `data.load_filesystem_stats`.
            ChartSpec("Filesystem Used", ["fs_used_percent"], unit="%"),
            ChartSpec("Filesystem Mounted", ["is_fs_mounted"], categorical=True),
            ChartSpec(
                "Bulk Downlink File (SHA256 of Path, First 3 Bytes)",
                ["bulk_downlink_file_path_sha256_prefix"],
                categorical=True,
            ),
        ],
    ),
    (
        "EPS Battery and State",
        [
            ChartSpec("Battery Voltage", ["eps_battery_voltage_V"], unit="V"),
            ChartSpec(
                "OBC ADC Battery Voltage",
                ["obc_adc_battery_voltage_V"],
                unit="V",
            ),
            ChartSpec("Battery Percent", ["eps_battery_percent"], unit="%"),
            ChartSpec(
                "OBC ADC Battery Percent",
                ["obc_adc_battery_percent"],
                unit="%",
            ),
            ChartSpec(
                "Battery Temperatures",
                ["eps_battery_temperature_0_C", "eps_battery_temperature_1_C"],
                unit="°C",
                labels=["sensor 0", "sensor 1"],
                valid_max=300.0,
            ),
            ChartSpec("EPS Uptime", ["eps_uptime_sec"], unit="s"),
            ChartSpec("EPS Fault Count", ["eps_total_fault_count"], unit=""),
            ChartSpec("EPS Error Code", ["eps_error_code"], unit=""),
            ChartSpec("EPS Mode", ["eps_mode"], categorical=True),
            ChartSpec("EPS Reset Cause", ["eps_reset_cause"], categorical=True),
        ],
    ),
    (
        "EPS Power Flow",
        [
            ChartSpec(
                "PCU Power, Instantaneous",
                ["eps_total_pcu_power_input_W", "eps_total_pcu_power_output_W"],
                unit="W",
                labels=["input", "output"],
            ),
            ChartSpec(
                "PCU Power, Average",
                [
                    "eps_total_avg_pcu_power_input_W",
                    "eps_total_avg_pcu_power_output_W",
                ],
                unit="W",
                labels=["input", "output"],
            ),
            ChartSpec(
                "Net Battery / Distributed Power, Average",
                [
                    "eps_total_avg_net_battery_power_W",
                    "eps_total_avg_power_distributed_W",
                ],
                unit="W",
                labels=["net battery", "distributed"],
            ),
            ChartSpec(
                "Subsystem Power Consumed",
                ["adcs_total_power_consumed_W", "gnss_power_consumed_W"],
                unit="W",
                labels=["ADCS (total)", "GNSS"],
            ),
        ],
    ),
    (
        "EPS Solar Channels",
        [
            ChartSpec(
                "MPPT Input Voltage",
                [
                    "eps_pcu_ch0_volt_in_mppt_V",
                    "eps_pcu_ch1_volt_in_mppt_V",
                    "eps_pcu_ch2_volt_in_mppt_V",
                    "eps_pcu_ch3_volt_in_mppt_V",
                    "eps_pcu_ch4_volt_in_mppt_V",
                ],
                unit="V",
                labels=["ch0", "ch1", "ch2", "ch3", "ch4"],
            ),
            ChartSpec(
                "MPPT Input Current",
                [
                    "eps_pcu_ch0_curr_in_mppt_A",
                    "eps_pcu_ch1_curr_in_mppt_A",
                    "eps_pcu_ch2_curr_in_mppt_A",
                    "eps_pcu_ch3_curr_in_mppt_A",
                    "eps_pcu_ch4_curr_in_mppt_A",
                ],
                unit="A",
                labels=["ch0", "ch1", "ch2", "ch3", "ch4"],
            ),
            ChartSpec(
                "MPPT Output Current",
                [
                    "eps_pcu_ch0_curr_ou_mppt_A",
                    "eps_pcu_ch1_curr_ou_mppt_A",
                    "eps_pcu_ch2_curr_ou_mppt_A",
                    "eps_pcu_ch3_curr_ou_mppt_A",
                    "eps_pcu_ch4_curr_ou_mppt_A",
                ],
                unit="A",
                labels=["ch0", "ch1", "ch2", "ch3", "ch4"],
            ),
        ],
    ),
    (
        "Operation State & RF Switch",
        [
            ChartSpec(
                "OBC Operation State", ["cts1_operation_state"], categorical=True
            ),
            ChartSpec("RBF Pin State", ["rbf_pin_state"], categorical=True),
            ChartSpec(
                "Active RF Switch Antenna", ["active_rf_switch_antenna"], unit=""
            ),
            ChartSpec(
                "RF Switch Control Mode",
                ["active_rf_switch_control_mode"],
                categorical=True,
            ),
        ],
    ),
    (
        "MPI",
        [
            ChartSpec("MPI RX Mode", ["mpi_rx_mode"], categorical=True),
            ChartSpec(
                "MPI Transceiver State", ["mpi_transceiver_state"], categorical=True
            ),
            ChartSpec(
                "MPI Last Stop Reason",
                ["mpi_last_reason_for_stopping"],
                categorical=True,
            ),
            ChartSpec(
                "MPI Last Temperature",
                ["mpi_last_temperature_C"],
                unit="°C",
                # -97/-99 and 125 are sentinel reports, not readings.
                valid_min=-90.0,
                valid_max=100.0,
            ),
        ],
    ),
    (
        "GNSS",
        [
            ChartSpec(
                "GNSS UART Interrupt Enabled",
                ["gnss_uart_interrupt_enabled"],
                categorical=True,
            ),
            ChartSpec("GNSS RX Mode", ["gnss_rx_mode"], categorical=True),
        ],
    ),
    (
        "ADCS Attitude",
        [
            ChartSpec(
                "Estimated Attitude",
                [
                    "adcs_estimated_roll_angle_deg",
                    "adcs_estimated_pitch_angle_deg",
                    "adcs_estimated_yaw_angle_deg",
                ],
                unit="deg",
                labels=["roll", "pitch", "yaw"],
            ),
            ChartSpec(
                "Estimated Angular Rate",
                [
                    "adcs_estimated_rate_x_deg_per_sec",
                    "adcs_estimated_rate_y_deg_per_sec",
                    "adcs_estimated_rate_z_deg_per_sec",
                ],
                unit="deg/s",
                labels=["x", "y", "z"],
            ),
            ChartSpec(
                "Angular Rate Norm",
                ["adcs_angular_rate_norm_deg_per_sec"],
                unit="deg/s",
            ),
            ChartSpec("Pointing Error", ["adcs_pointing_error_deg"], unit="deg"),
            ChartSpec(
                "Estimation Innovation Vector",
                [
                    "adcs_innovation_vector_x",
                    "adcs_innovation_vector_y",
                    "adcs_innovation_vector_z",
                ],
                labels=["x", "y", "z"],
            ),
            ChartSpec(
                "Estimated Gyro Bias",
                [
                    "adcs_estimated_gyro_bias_x_deg_per_sec",
                    "adcs_estimated_gyro_bias_y_deg_per_sec",
                    "adcs_estimated_gyro_bias_z_deg_per_sec",
                ],
                unit="deg/s",
                labels=["x", "y", "z"],
            ),
            ChartSpec(
                "Attitude Estimation Mode",
                ["adcs_attitude_estimation_mode"],
                categorical=True,
            ),
            ChartSpec("Control Mode", ["adcs_control_mode"], categorical=True),
            ChartSpec("Run Mode", ["adcs_run_mode"], categorical=True),
            ChartSpec("ASGP4 Mode", ["adcs_asgp4_mode"], categorical=True),
            ChartSpec(
                "Sun Above Local Horizon",
                ["adcs_sun_above_local_horizon"],
                categorical=True,
            ),
        ],
    ),
    (
        "ADCS Sensors & Actuators",
        [
            ChartSpec(
                "Reaction Wheel Speeds",
                [
                    "adcs_wheel_speed_x_rpm",
                    "adcs_wheel_speed_y_rpm",
                    "adcs_wheel_speed_z_rpm",
                ],
                unit="RPM",
                labels=["x", "y", "z"],
            ),
            ChartSpec(
                "Magnetic Field",
                [
                    "adcs_magnetic_field_x_uT",
                    "adcs_magnetic_field_y_uT",
                    "adcs_magnetic_field_z_uT",
                ],
                unit="µT",
                labels=["x", "y", "z"],
            ),
            ChartSpec(
                "Raw Coarse Sun Sensors",
                list(COARSE_SUN_SENSORS),
                unit="raw",
                labels=list(COARSE_SUN_SENSORS.values()),
            ),
        ],
    ),
]


# Tooltip time prefix for `trigger: "item"` charts whose `value[0]` is epoch ms.
_JS_TOOLTIP_TIME = (
    "new Date(p.value[0]).toISOString().replace('T', ' ').replace('Z', ' UTC')"
)


def _epoch_ms(df: pl.DataFrame, column: str = BEACON_TIME_COLUMN) -> list[int]:
    """`df[column]` as epoch milliseconds -- what ECharts' time axis takes
    natively. Much smaller on the wire, and faster to build and parse, than
    an ISO string per point.
    """
    return df[column].dt.epoch("ms").to_list()


def _numeric_series(
    df: pl.DataFrame,
    column: str,
    *,
    valid_min: float | None = None,
    valid_max: float | None = None,
) -> list[list[Any]]:
    sub = df.select(BEACON_TIME_COLUMN, column).drop_nulls()
    if valid_min is not None:
        sub = sub.filter(pl.col(column) >= valid_min)
    if valid_max is not None:
        sub = sub.filter(pl.col(column) <= valid_max)
    return [
        [ts, value]
        for ts, value in zip(_epoch_ms(sub), sub[column].to_list(), strict=True)
    ]


def _categorical_series(df: pl.DataFrame, column: str) -> list[list[Any]]:
    sub = df.select(BEACON_TIME_COLUMN, column).drop_nulls()
    return [
        [ts, str(value)]
        for ts, value in zip(_epoch_ms(sub), sub[column].to_list(), strict=True)
    ]


def chart_option(spec: ChartSpec, df: pl.DataFrame) -> dict[str, Any] | None:
    """Build an ECharts `option` dict for `spec` from `df`, or None if empty.

    `df` must contain `BEACON_TIME_COLUMN` plus every column in `spec.columns`.
    """
    available = [c for c in spec.columns if c in df.columns]
    if not available:
        return None

    # Perf notes (this page can have 40+ of these mounted/rebuilt at once, so
    # every bit of per-chart render cost multiplies):
    #  - animation off: skips the mount-in / update transition entirely.
    #  - no `dataZoom` slider: the slider is its own mini chart + DOM + drag
    #    handlers per instance; `inside` (wheel/pinch/drag-pan on the plot
    #    itself) covers zooming for a fraction of the cost.
    #  - `large`/`largeThreshold` (scatter only -- line series ignore it):
    #    switches ECharts to its batched fast path once a series has enough
    #    points to matter.
    #  - epoch-ms timestamps: see `_epoch_ms`.
    #  - small symbols: with this many beacons, bigger dots just pile up into
    #    a solid smear (and cost more to draw).
    if spec.categorical:
        column = available[0]
        data = _categorical_series(df, column)
        if not data:
            return None
        categories = sorted({row[1] for row in data})
        return {
            "animation": False,
            "useUTC": True,  # axis labels in UTC, matching the tooltips
            "title": {"text": spec.title, "textStyle": {"fontSize": 14}},
            "grid": {"left": 110, "right": 20, "top": 40, "bottom": 30},
            "tooltip": {
                "trigger": "item",
                ":formatter": f"p => {_JS_TOOLTIP_TIME} + '<br>' + p.value[1]",
            },
            "xAxis": {"type": "time"},
            "yAxis": {"type": "category", "data": categories},
            "dataZoom": [{"type": "inside"}],
            "series": [
                {
                    "type": "scatter",
                    "symbolSize": 3,
                    "data": data,
                    "color": _SERIES_COLORS[0],
                    "large": True,
                    "largeThreshold": 200,
                }
            ],
        }

    series: list[dict[str, Any]] = []
    any_data = False
    for i, column in enumerate(available):
        data = _numeric_series(
            df, column, valid_min=spec.valid_min, valid_max=spec.valid_max
        )
        if data:
            any_data = True
        series.append(
            {
                "name": spec.series_label(column),
                "yAxisIndex": 1 if column in spec.right_axis_columns else 0,
                "type": "line",
                "showSymbol": True,
                # A lone 2 px dot is all but invisible.
                "symbolSize": 6 if len(data) <= _SPARSE_POINTS else 2,
                "lineStyle": {"width": 1},
                "connectNulls": False,
                "data": data,
                "color": _SERIES_COLORS[i % len(_SERIES_COLORS)],
                "sampling": "lttb",
            }
        )
    if not any_data:
        return None

    y_axes: list[dict[str, Any]] = [{"type": "value", "name": spec.unit, "scale": True}]
    has_right_axis = any(c in spec.right_axis_columns for c in available)
    if has_right_axis:
        # With two axes, name each by its series so it's clear which is which.
        labels = [spec.series_label(c) for c in available]
        left_labels = [
            label
            for label, c in zip(labels, available, strict=True)
            if c not in spec.right_axis_columns
        ]
        right_labels = [
            label
            for label, c in zip(labels, available, strict=True)
            if c in spec.right_axis_columns
        ]
        y_axes[0]["name"] = spec.unit or ", ".join(left_labels)
        y_axes.append(
            {
                "type": "value",
                "name": spec.unit or ", ".join(right_labels),
                "scale": True,
                "position": "right",
                "splitLine": {"show": False},
            }
        )
    return {
        "animation": False,
        "useUTC": True,  # axis labels in UTC, matching the tooltips
        "title": {"text": spec.title, "textStyle": {"fontSize": 14}},
        "grid": {
            "left": 60,
            "right": 60 if has_right_axis else 20,
            "top": 40,
            "bottom": 30,
        },
        "tooltip": {"trigger": "axis"},
        # One scrolling row: long names would wrap over the plot.
        "legend": {
            "show": len(available) > 1,
            "top": 26,
            "type": "scroll",
            "width": "70%",  # Clear of the y-axis labels.
        },
        "xAxis": {"type": "time"},
        "yAxis": y_axes if has_right_axis else y_axes[0],
        "dataZoom": [{"type": "inside"}],
        "series": series,
    }


# Each packet type keeps its colour whichever ones are in the window.
_PACKET_TYPE_COLORS = dict(
    zip(PACKET_TYPE_ENUM.categories, _SERIES_COLORS, strict=True)
)


def packet_counts_histogram_option(
    counts: pl.DataFrame, *, title: str
) -> dict[str, Any] | None:
    """ECharts stacked-bar `option` of packet counts per time window, one
    stacked series per `packet_type`, or None if there are no packets.

    `counts` is `data.load_packet_counts_per_window`'s output. Windows where a
    type has no packets are filled with 0 so every stack lines up.
    """
    if counts.height == 0:
        return None

    windows = counts["window_start"].unique().sort()
    packet_types = counts["packet_type"].unique().sort().to_list()
    lookup = {
        (ts, pt): n
        for ts, pt, n in counts.select(
            "window_start", "packet_type", "count"
        ).iter_rows()
    }

    series = [
        {
            "name": packet_type,
            "type": "bar",
            "stack": "packets",
            "data": [
                [ts.isoformat(), lookup.get((ts, packet_type), 0)] for ts in windows
            ],
            # Grey: packets with no type (null).
            "color": _PACKET_TYPE_COLORS.get(packet_type, "#999"),
        }
        for packet_type in packet_types
    ]
    return {
        "animation": False,
        "useUTC": True,  # axis labels in UTC, matching the tooltips
        "title": {"text": title, "textStyle": {"fontSize": 14}},
        "grid": {"left": 60, "right": 20, "top": 64, "bottom": 30},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"show": True, "top": 26, "type": "scroll"},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "name": "packets", "minInterval": 1},
        "dataZoom": [{"type": "inside"}],
        "series": series,
    }


# Each time sync source keeps its colour whichever ones are in the window.
_TIME_SYNC_SOURCE_ORDER = [*TIME_SYNC_SOURCE_MAP.values(), "UNKNOWN"]


def receive_delay_option(medians: pl.DataFrame, *, title: str) -> dict[str, Any] | None:
    """ECharts scatter `option` of the median `received_at - utc_time` per
    window -- the correction to `+=` onto the satellite's clock -- one
    coloured series per time sync source, or None if there are none.

    `medians` is `data.beacon_receive_delay_medians`'s output. Each point's
    tooltip also shows its source and how many beacons its median is over
    (`value[2]`). A dashed line marks zero (clocks agree).
    """
    if medians.is_empty():
        return None
    present = set(medians["time_sync_source"].to_list())
    # Known sources in firmware order, then any the decoder didn't recognise
    # (e.g. "UNKNOWN(7)"), so each source's colour is stable.
    sources = [s for s in _TIME_SYNC_SOURCE_ORDER if s in present] + sorted(
        present - set(_TIME_SYNC_SOURCE_ORDER)
    )
    unrecognised_seen = 0
    series: list[dict[str, Any]] = []
    for source in sources:
        sub = medians.filter(pl.col("time_sync_source") == source)
        if source in _TIME_SYNC_SOURCE_ORDER:
            color_index = _TIME_SYNC_SOURCE_ORDER.index(source)
        else:
            color_index = len(_TIME_SYNC_SOURCE_ORDER) + unrecognised_seen
            unrecognised_seen += 1
        series.append(
            {
                "name": source,
                "type": "scatter",
                "symbolSize": 4,
                "data": [
                    [ts, round(median, 3), count]
                    for ts, median, count in zip(
                        _epoch_ms(sub, "window_start"),
                        sub["median_delay_sec"].to_list(),
                        sub["beacon_count"].to_list(),
                        strict=True,
                    )
                ],
                "color": _SERIES_COLORS[color_index % len(_SERIES_COLORS)],
            }
        )
    series[0]["markLine"] = {
        "silent": True,
        "symbol": "none",
        "lineStyle": {"type": "dashed", "color": "#999"},
        "label": {"show": False},
        "data": [{"yAxis": 0}],
    }
    return {
        "animation": False,
        "useUTC": True,  # axis labels in UTC, matching the tooltips
        "title": {"text": title, "textStyle": {"fontSize": 14}},
        "grid": {"left": 60, "right": 20, "top": 64, "bottom": 30},
        "tooltip": {
            "trigger": "item",
            ":formatter": (
                f"p => {_JS_TOOLTIP_TIME} + '<br>sync source: ' + p.seriesName"
                " + '<br>median ' + p.value[1].toFixed(1)"
                " + ' s over ' + p.value[2] + ' beacon(s)'"
            ),
        },
        "legend": {"show": True, "top": 26, "type": "scroll"},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "name": "s", "scale": True},
        "dataZoom": [{"type": "inside"}],
        "series": series,
    }


def receive_delay_vs_time_since_sync_option(
    points: pl.DataFrame, *, title: str
) -> dict[str, Any] | None:
    """ECharts scatter `option` of each beacon's `received_at - utc_time` (the
    correction to `+=` onto the satellite's clock) against hours since its
    last time sync, one series per (time sync source, oscillator MHz), or
    None if there are no points -- a series' slope is that clock's drift.

    `points` is `data.v5plus_receive_delay_vs_time_since_sync`'s output.
    Each point is `[hours since sync, correction, utc_time, seconds since
    sync]`; the last two are only for the tooltip.
    """
    if points.is_empty():
        return None
    keys = (
        points.select("time_sync_source", "oscillator_mhz")
        .unique()
        .sort("time_sync_source", "oscillator_mhz", nulls_last=True)
    )
    series: list[dict[str, Any]] = []
    for i, (source, mhz) in enumerate(keys.iter_rows()):
        sub = points.filter(
            (pl.col("time_sync_source") == source)
            & (
                pl.col("oscillator_mhz").is_null()
                if mhz is None
                else pl.col("oscillator_mhz") == mhz
            )
        )
        series.append(
            {
                "name": f"{source} @ {'?' if mhz is None else mhz} MHz",
                "type": "scatter",
                "symbolSize": 3,
                "data": [
                    [round(sec / 3600, 4), round(delay, 3), ts, sec]
                    for ts, sec, delay in zip(
                        _epoch_ms(sub),
                        sub["time_since_sync_sec"].to_list(),
                        sub["delay_sec"].to_list(),
                        strict=True,
                    )
                ],
                "color": _SERIES_COLORS[i % len(_SERIES_COLORS)],
                "large": True,
                "largeThreshold": 2000,
            }
        )
    series[0]["markLine"] = {
        "silent": True,
        "symbol": "none",
        "lineStyle": {"type": "dashed", "color": "#999"},
        "label": {"show": False},
        "data": [{"yAxis": 0}],
    }
    return {
        "animation": False,
        "title": {"text": title, "textStyle": {"fontSize": 14}},
        "grid": {"left": 60, "right": 30, "top": 64, "bottom": 40},
        "tooltip": {
            "trigger": "item",
            ":formatter": (
                "p => p.seriesName + '<br>' + new Date(p.value[2]).toISOString()"
                ".replace('T', ' ').replace('Z', ' UTC') + '<br>'"
                " + p.value[3] + ' s since sync<br>correction '"
                " + p.value[1].toFixed(1) + ' s'"
            ),
        },
        "legend": {"show": True, "top": 26, "type": "scroll"},
        "xAxis": {
            "type": "value",
            "name": "h since sync",
            "nameLocation": "middle",
            "nameGap": 25,
            "min": 0,
        },
        "yAxis": {"type": "value", "name": "s", "scale": True},
        "dataZoom": [{"type": "inside", "xAxisIndex": 0}],
        "series": series,
    }


def channel_states_option(
    states: pl.DataFrame, *, title: str, alert: bool = False
) -> dict[str, Any] | None:
    """ECharts `option` showing which channels/flags were on over time, or
    None if `states` has no rows (or no channels).

    `states` is `BEACON_TIME_COLUMN` plus one bool column per channel (see
    `data.eps_channel_states` / `data.adcs_channel_states` /
    `data.adcs_error_states`). Each channel is a row on a category y-axis
    (first column at the top), with a mark per beacon: green where the
    channel was on, grey where it was off. Gaps are stretches with no beacon
    at all. `alert=True` is for error flags: red "set" marks instead of
    green "on" ones.
    """
    channels = [c for c in states.columns if c != BEACON_TIME_COLUMN]
    if states.is_empty() or not channels:
        return None

    long = states.unpivot(
        index=BEACON_TIME_COLUMN, on=channels, variable_name="channel", value_name="on"
    )

    def _points(*, on: bool) -> list[list[Any]]:
        sub = long.filter(pl.col("on") == on)
        return [
            [ts, channel]
            for ts, channel in zip(
                _epoch_ms(sub), sub["channel"].to_list(), strict=True
            )
        ]

    return {
        "animation": False,
        "useUTC": True,  # axis labels in UTC, matching the tooltips
        "title": {"text": title, "textStyle": {"fontSize": 14}},
        "grid": {"left": 190, "right": 20, "top": 50, "bottom": 30},
        "tooltip": {
            "trigger": "item",
            ":formatter": (
                f"p => {_JS_TOOLTIP_TIME} + '<br>' + p.value[1] + ': ' + p.seriesName"
            ),
        },
        "legend": {"show": True, "top": 26},
        "xAxis": {"type": "time"},
        # Category axes run bottom-up, so reverse to put the first channel on top.
        "yAxis": {"type": "category", "data": channels[::-1]},
        "dataZoom": [{"type": "inside"}],
        "series": [
            {
                "name": name,
                "type": "scatter",
                "symbol": "rect",
                "symbolSize": [4, height],
                "data": _points(on=on),
                "color": color,
                "large": True,
                "largeThreshold": 2000,
            }
            for name, on, color, height in (
                (
                    "set" if alert else "on",
                    True,
                    _CHANNEL_ALERT_COLOR if alert else _CHANNEL_ON_COLOR,
                    14,
                ),
                ("clear" if alert else "off", False, _CHANNEL_OFF_COLOR, 8),
            )
        ],
    }


def collection_timeline_option(
    timeline: pl.DataFrame,
    *,
    sources: Sequence[str],
    title: str,
    bin_label: str,
) -> dict[str, Any] | None:
    """ECharts `option` with one swimlane per source, a mark at each
    `collected_at` bin -- or None if `timeline` has no rows.

    `timeline` is `source` + `collected_at` (each bin's start) + `count`
    (see `collection_timeline.load_collection_timeline`), with `bin_label`
    the bins' width for the tooltip, e.g. "15 sec"; lanes run top to bottom in
    `sources` order, each labelled with its total count. There can be tens
    of thousands of points, so each goes out as compactly as it can -- epoch
    ms, the lane's index on the y axis, and the bin's count -- and the
    tooltip formats them itself.
    """
    if timeline.is_empty():
        return None
    counts = dict(
        timeline.group_by(pl.col("source").cast(pl.String))
        .agg(pl.col("count").sum())
        .iter_rows()
    )
    lanes = {source: f"{source} ({counts.get(source, 0):,})" for source in sources}
    series: list[dict[str, Any]] = []
    for index, source in enumerate(sources):
        # Category axes run bottom-up, so the first source is the last index.
        lane_index = len(sources) - 1 - index
        points = timeline.filter(pl.col("source") == source).select(
            pl.col("collected_at").dt.epoch("ms"), "count"
        )
        series.append(
            {
                "name": lanes[source],
                "type": "scatter",
                "symbol": "rect",
                "symbolSize": [2, 18],
                "data": [[ms, lane_index, count] for ms, count in points.iter_rows()],
                "color": _SERIES_COLORS[index % len(_SERIES_COLORS)],
                "large": True,
                "largeThreshold": 2000,
            }
        )
    return {
        "animation": False,
        "useUTC": True,  # axis labels in UTC, matching the tooltips
        "title": {"text": title, "textStyle": {"fontSize": 14}},
        "grid": {"left": 170, "right": 30, "top": 40, "bottom": 70},
        "tooltip": {
            "trigger": "item",
            ":formatter": (
                "p => p.seriesName.replace(/ \\(.*/, '') + '<br>' + new Date("
                "p.value[0]).toISOString().replace('T', ' ').replace('Z', ' UTC')"
                f" + '<br>' + p.value[2].toLocaleString() + 'x over {bin_label}'"
            ),
        },
        "xAxis": {"type": "time"},
        # Category axes run bottom-up, so reverse to put the first source on top.
        "yAxis": {"type": "category", "data": list(lanes.values())[::-1]},
        "dataZoom": [
            {"type": "inside", "filterMode": "weakFilter"},
            {"type": "slider", "filterMode": "weakFilter", "bottom": 15},
        ],
        "series": series,
    }
