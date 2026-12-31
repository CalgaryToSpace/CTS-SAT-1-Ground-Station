"""The "Pipeline Status" page: an at-a-glance view of whether the
processing pipeline is up to date and working -- whether the daemon is
alive and what it's doing right now, row counts and freshness timestamps at
every stage, a per-decoder-tool scoreboard, and the most recently received
packets -- see `pipeline_status` for the data layer.

The daemon card is also the one control on this page: "Trigger Pipeline" asks a
running daemon to start its next run immediately instead of waiting out its
interval. Both directions go through files in `data_dir` -- see
`cts1_processing_pipeline.daemon_signals`.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["build_pipeline_status_page"]

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import orjson
from nicegui import run, ui

from cts1_mo_tools.cts1_processing_pipeline import daemon_signals
from cts1_mo_tools.cts1_processing_pipeline.daemon_signals import DaemonState
from cts1_mo_tools.plural import plural
from cts1_mo_tools.time_str import age_str, duration_str

from . import pipeline_status as status_data
from .export_tables import TABLE_SPECS
from .layout import page_shell

if TYPE_CHECKING:
    import polars as pl

REFRESH_INTERVAL_SEC = 30.0


def _read_build_info_file(path: str) -> str:
    """The contents of a build-info file baked in at image build time (see
    Dockerfile.web) -- "unknown" if missing, e.g. a plain
    `uv run cts1_serve_dashboard` outside Docker.
    """
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "unknown"


GIT_COMMIT = _read_build_info_file("/etc/project_git_commit")
BUILD_DATE = _read_build_info_file("/etc/project_build_date")

REPO_URL = "https://github.com/CalgaryToSpace/CTS-SAT-1-Ground-Station"

# Past these ages, a freshness timestamp is flagged yellow/red -- SatNOGS
# overpasses aren't constant, so a short gap is normal, but the pipeline
# genuinely stalling for hours is the thing this page exists to catch.
STALE_WARNING_AFTER = timedelta(minutes=90)
STALE_ERROR_AFTER = timedelta(hours=6)

RECENT_PACKETS_LIMIT = 25

# The daemon card refreshes far more often than the rest of the page: it's
# a live "is it working right now" indicator, and the file behind it is a
# few hundred bytes (versus the parquet scans everything else here does).
DAEMON_REFRESH_INTERVAL_SEC = 3.0

# How the daemon's published state renders: (label, Quasar color, icon).
_DAEMON_STATE_DISPLAY = {
    DaemonState.PROCESSING: ("Daemon is running...", "primary", "sync"),
    DaemonState.SLEEPING: ("Daemon is idle, waiting", "positive", "schedule"),
    DaemonState.STARTING: ("Daemon is starting up", "primary", "hourglass_empty"),
    DaemonState.UNKNOWN: ("Daemon is running", "primary", "help"),
}


def _source_icon(source: str) -> None:
    """A small info icon carrying a tooltip naming the pipeline step + table
    (+ column, where relevant) a value was pulled from, so a viewer can
    tell at a glance which stage to go investigate.
    """
    ui.icon("info", size="14px", color="grey").classes("cursor-help").tooltip(source)


def _staleness(value: datetime) -> tuple[str, str]:
    """(Quasar color, icon) for how stale `value` is, per the thresholds above."""
    age = datetime.now(UTC) - value
    if age > STALE_ERROR_AFTER:
        return "negative", "error"
    if age > STALE_WARNING_AFTER:
        return "warning", "warning"
    return "positive", "check_circle"


def _freshness_row(label: str, value: datetime | None, *, source: str) -> None:
    with ui.row().classes("w-full items-center justify-between"):
        with ui.row().classes("items-center gap-1"):
            ui.label(label).classes("text-caption text-grey text-uppercase")
            _source_icon(source)
        if value is None:
            with ui.row().classes("items-center gap-1"):
                ui.icon("help", color="grey")
                ui.label("no data yet").classes("text-caption text-grey")
            return

        color, icon = _staleness(value)
        with ui.row().classes("items-center gap-1"):
            ui.icon(icon, color=color)
            ui.label(f"{value:%Y-%m-%d %H:%M:%S} UTC ({age_str(value)})").classes(
                f"text-{color}"
            )


def _stat_tile(label: str, value: str) -> None:
    with ui.column().classes("gap-0"):
        ui.label(label).classes("text-caption text-grey text-uppercase")
        ui.label(value).classes("text-2xl font-bold")


def _plain_row(label: str, value: str | None, *, source: str) -> None:
    """Same layout as `_freshness_row`, but with no staleness coloring --
    for facts like "first packet ever" or "largest historical gap" that
    are just informational, not a live health signal to flag yellow/red.
    """
    with ui.row().classes("w-full items-center justify-between"):
        with ui.row().classes("items-center gap-1"):
            ui.label(label).classes("text-caption text-grey text-uppercase")
            _source_icon(source)
        if value is None:
            with ui.row().classes("items-center gap-1"):
                ui.icon("help", color="grey")
                ui.label("no data yet").classes("text-caption text-grey")
            return
        ui.label(value)


def _first_packet_value(value: datetime | None) -> str | None:
    if value is None:
        return None
    return f"{value:%Y-%m-%d %H:%M:%S} UTC ({age_str(value)})"


def _largest_gap_value(summary: status_data.PacketCompletenessSummary) -> str | None:
    if (
        summary.largest_gap is None
        or summary.largest_gap_from is None
        or summary.largest_gap_to is None
    ):
        return None
    return (
        f"{duration_str(summary.largest_gap)} "
        f"(from {summary.largest_gap_from:%Y-%m-%d %H:%M:%S} "
        f"to {summary.largest_gap_to:%Y-%m-%d %H:%M:%S} UTC)"
    )


def _counts_section(
    counts: status_data.PipelineCounts,
    completeness: status_data.PacketCompletenessSummary,
) -> None:
    with ui.card().classes("w-full"):
        ui.label("Pipeline Counts").classes("text-lg font-bold")
        with ui.row().classes("w-full gap-8 flex-wrap mt-2"):
            _stat_tile("Observations", f"{counts.total_observations:,}")
            _stat_tile("Raw decodes", f"{counts.total_raw_decodes:,}")
            _stat_tile("Distinct packets", f"{counts.total_distinct_packets:,}")
            _stat_tile("Decoded packets", f"{counts.total_decoded_packets:,}")
            _stat_tile("Satellite events", f"{counts.total_satellite_events:,}")
            _stat_tile("TCMD responses", f"{counts.total_tcmd_responses:,}")
        if counts.decode_backlog:
            with ui.row().classes("items-center gap-2 mt-2"):
                ui.icon("warning", color="warning")
                ui.label(
                    f"{plural(counts.decode_backlog, 'distinct packet')} "
                    f"{'has' if counts.decode_backlog == 1 else 'have'}n't been "
                    "run through step 3 (decoding) yet."
                ).classes("text-warning")

        ui.separator().classes("mt-2")
        with ui.row().classes("w-full gap-8 flex-wrap items-start mt-2"):
            with ui.column().classes("flex-1 min-w-72 gap-0"):
                ui.label("Freshness").classes("text-base font-medium")
                _freshness_row(
                    "Latest observation end (SatNOGS)",
                    counts.latest_observation_end,
                    source="Step 0 · raw_observations.parquet · end",
                )
                _freshness_row(
                    "Latest packet received",
                    counts.latest_packet_received_at,
                    source="Step 1 · raw_packets.parquet · received_at",
                )
                _freshness_row(
                    "Latest packet ingested locally",
                    counts.latest_packet_ingested_at,
                    source="Step 1 · raw_packets.parquet · ingested_at",
                )
                _freshness_row(
                    "Latest decoder run",
                    counts.latest_decoder_run_at,
                    source="Step 1 · decoder_runs.parquet · run_at",
                )
                _freshness_row(
                    "Latest decode (step 3)",
                    counts.latest_decoded_at,
                    source=(
                        "Step 3 · everything_decoded.parquet · file "
                        "last-written time (rewritten whole on every run, "
                        "so no per-row timestamp)"
                    ),
                )
                _freshness_row(
                    "Latest satellite events run (step 6)",
                    counts.latest_satellite_events_at,
                    source=(
                        "Step 6 · satellite_events_from_beacons.parquet · "
                        "file last-written time (rewritten whole on every "
                        "run, so no per-row timestamp)"
                    ),
                )
                _freshness_row(
                    "Latest TCMD response reassembly run (step 4)",
                    counts.latest_tcmd_responses_at,
                    source=(
                        "Step 4 · reassembled_tcmd_responses.parquet · "
                        "file last-written time (rewritten whole on every "
                        "run, so no per-row timestamp)"
                    ),
                )

            with ui.column().classes("flex-1 min-w-72 gap-0"):
                ui.label("Completeness").classes("text-base font-medium")
                _plain_row(
                    "First packet ever received",
                    _first_packet_value(completeness.first_received_at),
                    source="Step 3 · everything_decoded.parquet · received_at",
                )
                _plain_row(
                    "Largest gap (entire history)",
                    _largest_gap_value(completeness),
                    source="Step 3 · everything_decoded.parquet · received_at",
                )


# Tables whose newest row timestamp is itself a health signal (data should
# arrive every pass) -- the same ones the Freshness lines flag. Every other
# table's data is legitimately sporadic (TLEs, MPI runs, outages...), so only
# its "Last Ran" is flagged.
_FLAG_LATEST_ROW_FILENAMES = frozenset(
    {
        status_data.RAW_OBSERVATIONS_FILENAME,
        status_data.RAW_PACKETS_FILENAME,
        status_data.DECODER_RUNS_FILENAME,
    }
)

# A cell colored + iconed per its row's `<column>_color`/`<column>_icon`
# (blank = no flag), matching the Freshness lines' look.
_STALENESS_CELL_SLOT = r"""
    <q-td :props="props"
        :class="props.row[props.col.name + '_color']
            ? 'text-' + props.row[props.col.name + '_color'] : ''">
        <q-icon v-if="props.row[props.col.name + '_icon']"
            :name="props.row[props.col.name + '_icon']" class="q-mr-xs" />
        {{ props.value }}
    </q-td>
"""


def _staleness_cell(value: datetime | None, *, flag: bool) -> dict[str, str]:
    """The cell text + optional `_color`/`_icon` keys `_STALENESS_CELL_SLOT` reads."""
    if value is None:
        return {"": "no data yet", "_color": "grey", "_icon": "help"}
    color, icon = _staleness(value) if flag else ("", "")
    return {
        "": f"{value:%Y-%m-%d %H:%M:%S} UTC ({age_str(value)})",
        "_color": color,
        "_icon": icon,
    }


def _table_freshness_table(
    tables: list[status_data.TableFreshness], runtimes: dict[str, timedelta]
) -> None:
    with ui.card().classes("w-full"):
        ui.label("Table Freshness").classes("text-lg font-bold")
        ui.label(
            '"Last Ran" is when the step last wrote the table; "Latest Data" '
            'is the newest value of its time column; "Last Runtime" is how '
            "long the step took on the daemon's last completed run."
        ).classes("text-caption text-grey")
        columns = [
            {"name": "step", "label": "Step", "field": "step", "align": "left"},
            {"name": "table", "label": "Table Name", "field": "table", "align": "left"},
            {
                "name": "last_ran",
                "label": "Last Ran",
                "field": "last_ran",
                "align": "left",
            },
            {
                "name": "last_runtime",
                "label": "Last Runtime",
                "field": "last_runtime",
                "align": "left",
            },
            {
                "name": "latest_data",
                "label": "Latest Data",
                "field": "latest_data",
                "align": "left",
            },
            {
                "name": "time_column",
                "label": "Time Column",
                "field": "time_column",
                "align": "left",
            },
            {"name": "row_count", "label": "Rows", "field": "row_count"},
        ]
        rows = []
        for t in tables:
            runtime = runtimes.get(daemon_signals.step_id(t.step))
            row = {
                "step": t.step,
                "last_runtime": duration_str(runtime) if runtime is not None else "",
                "table": t.filename.removesuffix(".parquet"),
                "time_column": t.time_column or "",
                "row_count": f"{t.row_count:,}",
            }
            for key, value, flag in (
                ("last_ran", t.last_written_at, True),
                (
                    "latest_data",
                    t.latest_row_at,
                    t.filename in _FLAG_LATEST_ROW_FILENAMES,
                ),
            ):
                row |= {
                    key + k: v for k, v in _staleness_cell(value, flag=flag).items()
                }
            rows.append(row)
        table = ui.table(columns=columns, rows=rows, row_key="table").classes("w-full")
        table.props("dense flat")
        table.add_slot("body-cell-last_ran", _STALENESS_CELL_SLOT)
        table.add_slot("body-cell-latest_data", _STALENESS_CELL_SLOT)


def _daemon_state_display(
    status: daemon_signals.DaemonStatus | None,
) -> tuple[str, str, str]:
    """(label, color, icon) for the daemon indicator.

    A status file that exists but has gone stale is reported as "not
    responding" rather than "not running": the difference matters when
    deciding whether to go look at the daemon's logs or just start it.
    """
    if status is None:
        return ("Daemon has never run", "grey", "help")
    if status.state is DaemonState.STOPPED:
        return ("Daemon is stopped", "grey", "stop_circle")
    if not status.is_live:
        return ("Daemon is not responding", "negative", "error")
    return _DAEMON_STATE_DISPLAY.get(
        status.state, _DAEMON_STATE_DISPLAY[DaemonState.UNKNOWN]
    )


def _daemon_detail_text(status: daemon_signals.DaemonStatus | None) -> str | None:
    """The second line under the indicator: what the daemon said it was
    doing, and how long ago it said so.
    """
    if status is None:
        return (
            "No daemon status file in the data directory yet -- start the "
            "daemon (`cts1_processing_pipeline daemon`) to populate it."
        )
    parts: list[str] = []
    if status.detail:
        parts.append(status.detail)
    if status.progress is not None and status.is_processing:
        parts.append(str(status.progress))
    if status.updated_at is not None:
        parts.append(f"last heartbeat {age_str(status.updated_at)}")
    if status.last_run_finished_at is not None and not status.is_processing:
        parts.append(f"last run finished {age_str(status.last_run_finished_at)}")
    return " · ".join(parts) if parts else None


def _daemon_section(data_dir: Path) -> None:
    """The daemon indicator + "Trigger Pipeline" button.

    Refreshes on its own short timer (`DAEMON_REFRESH_INTERVAL_SEC`) rather
    than with the rest of the page, so "daemon is running..." appears
    within a few seconds of pressing the button instead of up to
    `REFRESH_INTERVAL_SEC` later.
    """

    @ui.refreshable
    def indicator() -> None:
        status = daemon_signals.read_status(data_dir)
        pending = daemon_signals.read_trigger_request(data_dir)
        label, color, icon = _daemon_state_display(status)

        with ui.column().classes("gap-0"):
            with ui.row().classes("items-center gap-2"):
                if status is not None and status.is_processing:
                    ui.spinner(size="sm", color=color)
                else:
                    ui.icon(icon, color=color)
                ui.label(label).classes(f"text-{color} text-base font-medium")
            detail = _daemon_detail_text(status)
            if detail:
                ui.label(detail).classes("text-caption text-grey")
            if (
                status is not None
                and status.is_processing
                and status.progress is not None
            ):
                ui.linear_progress(
                    value=status.progress.fraction, show_value=False, color=color
                ).classes("w-64").tooltip(str(status.progress))
            if pending is not None:
                # The daemon only looks for the request between runs, so a
                # request raised mid-run legitimately sits here for a while
                # -- say so, rather than leaving the button looking stuck.
                requested = (
                    f" (requested {age_str(pending.requested_at)})"
                    if pending.requested_at is not None
                    else ""
                )
                ui.label(
                    f"Pipeline run requested{requested} -- the daemon picks "
                    "this up when its current run finishes."
                ).classes("text-caption text-primary")

    def _trigger_pipeline() -> None:
        status = daemon_signals.read_status(data_dir)
        try:
            daemon_signals.request_pipeline_run(data_dir, note="web UI")
        except OSError as exc:
            ui.notify(f"Could not write the trigger request: {exc}", type="negative")
            return
        if status is None or not status.is_live:
            ui.notify(
                "Pipeline run requested, but no daemon appears to be running "
                "-- it will be picked up when one starts.",
                type="warning",
            )
        elif status.is_processing:
            ui.notify(
                "Pipeline run requested -- the daemon is mid-run and will "
                "start another pass right after this one.",
                type="info",
            )
        else:
            ui.notify(
                "Pipeline run requested -- the daemon starts shortly.",
                type="positive",
            )
        indicator.refresh()

    with (
        ui.card().classes("w-full"),
        ui.row().classes("w-full items-center justify-between gap-4 flex-wrap"),
    ):
        indicator()
        ui.button("Trigger Pipeline", icon="bolt", on_click=_trigger_pipeline).tooltip(
            "Ask the daemon to start a pipeline run immediately, instead "
            "of waiting out the rest of its interval."
        )

    ui.timer(DAEMON_REFRESH_INTERVAL_SEC, indicator.refresh)


def _decoder_tools_table(stats: list[status_data.DecoderToolStats]) -> None:
    with ui.card().classes("w-full"):
        ui.label("Decoder Tool Scoreboard").classes("text-lg font-bold")
        if not stats:
            ui.label("No decoder runs recorded yet.").classes("text-caption text-grey")
            return

        ui.label(
            'Distinct packets with a valid CRC. "Only this decoder" is what '
            'would be lost without it. "Usable audio" counts just the recordings '
            "that both an audio decoder and the SatNOGS live data found packets "
            "in, so a station's bad audio isn't held against the audio decoders. "
            "Runtime is per observation, without the audio download; for the "
            "live data, it's the time to download its packets. Blank until a "
            "decoder has run since it was first recorded."
        ).classes("text-caption text-grey")

        columns = [
            {"name": name, "label": label, "field": name}
            for name, label in (
                ("decoder", "Decoder"),
                ("only", "Only This Decoder"),
                ("only_usable_audio", "Only This Decoder (Usable Audio)"),
                ("found", "Found"),
                ("failed_runs", "Failed Runs"),
                ("avg_runtime_ms", "Avg Runtime (ms)"),
                ("last_version", "Version"),
                ("last_run_at", "Last Run"),
            )
        ]
        rows = [
            {
                "decoder": s.decoder,
                "only": f"{s.only_count:,}",
                "only_usable_audio": f"{s.only_usable_audio_count:,}",
                "found": f"{s.found_count:,} ({s.found_share:.1%})",
                "failed_runs": f"{s.failed_run_count:,} of {s.run_count:,}",
                "avg_runtime_ms": (
                    f"{s.avg_runtime_ms:,.0f}" if s.avg_runtime_ms is not None else ""
                ),
                "last_version": s.last_version or "",
                "last_run_at": (
                    f"{s.last_run_at:%Y-%m-%d %H:%M:%S} ({age_str(s.last_run_at)})"
                    if s.last_run_at is not None
                    else "never"
                ),
            }
            for s in stats
        ]
        ui.table(columns=columns, rows=rows, row_key="decoder").classes("w-full")


def _decoders_display(decoders_json: str | None) -> str:
    """`["a","b"]` -> `"a, b"`, tolerant of a null/malformed cell."""
    if not decoders_json:
        return ""
    try:
        return ", ".join(orjson.loads(decoders_json))
    except (orjson.JSONDecodeError, TypeError):
        return decoders_json


def _recent_packets_table(recent: pl.DataFrame) -> None:
    with ui.card().classes("w-full"):
        ui.label("Most Recent Packets").classes("text-lg font-bold")
        if recent.is_empty():
            ui.label("Nothing decoded yet.").classes("text-caption text-grey")
            return

        columns = [
            {"name": "received_at", "label": "Received", "field": "received_at"},
            {"name": "packet_type", "label": "Type", "field": "packet_type"},
            {"name": "csp_crc_valid", "label": "CRC OK?", "field": "csp_crc_valid"},
            {"name": "decoders", "label": "Decoders", "field": "decoders"},
            {"name": "general_message", "label": "Message", "field": "general_message"},
        ]
        rows = [
            {
                "received_at": f"{r['received_at']:%Y-%m-%d %H:%M:%S}",
                "packet_type": r.get("packet_type") or "",
                "csp_crc_valid": "yes" if r.get("csp_crc_valid") else "no",
                "decoders": _decoders_display(r.get("decoders")),
                "general_message": (r.get("general_message") or "")[:80],
            }
            for r in recent.to_dicts()
        ]
        table = ui.table(columns=columns, rows=rows, row_key="received_at").classes(
            "w-full"
        )
        table.add_slot(
            "body-cell-csp_crc_valid",
            r"""
                <q-td :props="props"
                    :class="props.value === 'yes' ? 'text-positive' : 'text-negative'">
                    {{ props.value }}
                </q-td>
            """,
        )


@dataclass(frozen=True)
class _PageData:
    """Everything `content()` renders, loaded up front by `_load_page_data`
    so the (slow, parquet-scanning) loading can run off the event loop.
    """

    counts: status_data.PipelineCounts
    tables: list[status_data.TableFreshness]
    step_runtimes: dict[str, timedelta]
    completeness: status_data.PacketCompletenessSummary
    decoder_stats: list[status_data.DecoderToolStats]
    recent: pl.DataFrame


def _load_page_data(data_dir: Path) -> _PageData:
    """Blocking -- run it via `run.io_bound`."""
    parquet_path = data_dir / status_data.DECODED_PACKETS_FILENAME
    return _PageData(
        counts=status_data.pipeline_counts(data_dir),
        tables=status_data.table_freshness(
            data_dir, ((t.step, t.filename, t.time_column) for t in TABLE_SPECS)
        ),
        step_runtimes=daemon_signals.read_step_runtimes(data_dir),
        completeness=status_data.packet_completeness_summary(parquet_path),
        decoder_stats=status_data.decoder_tool_stats(data_dir),
        recent=status_data.latest_packets(parquet_path, n=RECENT_PACKETS_LIMIT),
    )


def build_pipeline_status_page(data_dir: Path) -> None:
    @ui.refreshable
    def content(page_data: _PageData | None) -> None:
        if page_data is None:
            ui.spinner(size="lg")
            return
        _counts_section(page_data.counts, page_data.completeness)
        _table_freshness_table(page_data.tables, page_data.step_runtimes)
        _decoder_tools_table(page_data.decoder_stats)
        _recent_packets_table(page_data.recent)

    async def _reload() -> None:
        # Load in a thread, then rebuild synchronously: scanning the
        # parquet files on the event loop stalls the websocket (the
        # "Reconnecting" banner), and loading inside an async refreshable
        # would leave the section empty -- page collapsed, scroll position
        # lost -- for the whole load.
        page_data = await run.io_bound(_load_page_data, data_dir)
        if page_data is None:  # Only when the server's shutting down.
            return
        content.refresh(page_data)

    with page_shell():
        with ui.column().classes("gap-0"):
            ui.label("Pipeline Status").classes("text-2xl font-bold")
            with ui.row().classes("items-center gap-1"):
                ui.label(f"Build {GIT_COMMIT} · {BUILD_DATE} ·").classes(
                    "text-caption text-grey"
                )
                # Right next to the build it was built from: the commit
                # here is only useful if you can go look at it.
                ui.link("GitHub", REPO_URL, new_tab=True).classes("text-caption")
        _daemon_section(data_dir)
        content(None)  # Filled in by the timer's first, immediate, `_reload`.

    ui.timer(REFRESH_INTERVAL_SEC, _reload)
