"""The "Overpasses" page: recent and upcoming passes of the satellite over
the uplink ground station (RAO by default), predicted from the latest TLE in
the TLE history -- see `overpasses` for the data layer.

Past passes also show how many telecommands were uplinked during them, from
the beacons around each one -- see `uplinks.tcmds_uplinked_per_pass`.

Signed in (see `plan_ops_page`), each RAO pass also links to the Plan page at
it, with its notes there (planner, uplinker, ...) shown here too.

Each pass can be ticked to get a browser notification shortly before (and
at) its AOS. Notifications are sent from this page, so it has to stay open
(a background tab is fine) for them to arrive.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["build_overpasses_page"]

import json
import zoneinfo
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path  # noqa: TC003 -- tyro needs this at runtime elsewhere
from typing import Any

import polars as pl
from loguru import logger
from nicegui import app, events, run, ui

from cts1_mo_tools.cts1_processing_pipeline.step_5_collect_satellite_telemetry import (
    pipeline as step_5_pipeline,
)
from cts1_mo_tools.time_str import age_str, duration_str

from . import overpasses, plan_ops, uplinks
from .layout import add_live_times, page_shell
from .plan_auth import signed_in_user

DEFAULT_DAYS_AHEAD = 2.0
DEFAULT_DAYS_BACK = 2.0
DEFAULT_MIN_ELEVATION_DEG = 5.0
COUNTDOWN_REFRESH_INTERVAL_SEC = 1.0

DEFAULT_NOTIFY_LEAD_MIN = 5.0

# Remembered per-browser (in `app.storage.user`) so the ticked passes survive
# page reloads and later visits.
_NOTIFY_AOS_STORAGE_KEY = "overpass_notify_aos"
_NOTIFY_LEAD_STORAGE_KEY = "overpass_notify_lead_min"
_SHOW_EXTRA_COLUMNS_STORAGE_KEY = "overpass_show_extra_columns"
_EXTRA_COLUMNS = ("duration", "direction")
"""Hidden unless the switch above the passes table shows them."""
# A ticked pass is matched to freshly-predicted passes by AOS: a newer TLE
# shifts a pass's AOS by seconds, while consecutive passes are ~90 min apart.
_NOTIFY_MATCH_TOLERANCE = timedelta(minutes=5)
# A notification is only sent if the page notices it's due within this long
# of its trigger time, so reopening the page later doesn't send stale ones.
_NOTIFY_FIRE_WINDOW = timedelta(minutes=1)
# Ticked passes this long past their AOS are forgotten.
_NOTIFY_FORGET_AFTER = timedelta(days=1)

# Row tints for each pass status, translucent so they work in dark mode too,
# plus an accent bar down the row's left edge.
_ROW_CSS = """
    .overpass-row-done > td { opacity: 0.55; }
    .overpass-row-done { background: rgba(128, 128, 128, 0.10); }
    .overpass-row-done > td:first-child { box-shadow: inset 4px 0 0 #9e9e9e; }
    .overpass-row-in-progress { background: rgba(33, 186, 69, 0.20); }
    .overpass-row-in-progress > td { font-weight: 600; }
    .overpass-row-in-progress > td:first-child {
        box-shadow: inset 4px 0 0 #21ba45;
    }
    .overpass-row-upcoming { background: rgba(25, 118, 210, 0.07); }
    .overpass-row-upcoming > td:first-child { box-shadow: inset 4px 0 0 #1976d2; }
    .overpass-row-used { background: rgba(0, 150, 136, 0.12); }
    .overpass-row-used > td:first-child { box-shadow: inset 4px 0 0 #009688; }
"""
# Header labels wrap and every column shrinks to its body (`width: 1px` lays
# the table out at its min-content width).
_TABLE_CSS = """
    .overpass-table table.q-table { width: 1px; }
    .overpass-table thead th { white-space: normal; }
    /* The group labels' row: one short line, not Quasar's 48px row. */
    .overpass-table thead tr.group-row { height: auto; }
    .overpass-table thead tr.group-row th { padding-top: 2px; padding-bottom: 2px; }
    .overpass-table th.group-divider { border-left: 1px solid #8886; }
    /* Long pass notes: their first lines, then "…"; all of it on hover. */
    .overpass-table .note-clamp {
        display: -webkit-box;
        -webkit-box-orient: vertical;
        -webkit-line-clamp: 3;
        overflow: hidden;
        white-space: pre-wrap;
    }
    /* Compact (see `_passes_table`): full width, one-line headers. */
    .overpass-table-compact table.q-table { width: 100%; }
    .overpass-table-compact thead th { white-space: nowrap; }
"""
_CLAMPED_NOTES = ("summary", "notes")
"""The pass note columns cut to a few lines (see `_TABLE_CSS`)."""
_AGENDA_ROLES = {
    "planner": "Planner",
    "uplinker": "Uplinker",
    "approved_by": "Approved by",
}
"""The pass notes shown in the Agenda column, a line each under its lock."""
# The table's column groups, each by its first column (in order); labelled in
# a header row above the columns', styled as on the MPI Data page.
_COLUMN_GROUPS = {
    "status": "",
    "plan": "Plan (from the Plan page)",
    "tcmd_counts": "Uplinked TCMDs (from beacons)",
    "max_elevation": "Orbit (predicted from the TLE)",
    "notify": "Browser",  # Not "": the header spans each group by its label.
}
_ROW_CLASS_FN = """
    row => ({
        'In Pass': 'overpass-row-in-progress',
        'Upcoming': 'overpass-row-upcoming',
        'Over': 'overpass-row-done',
        'Uplinked': 'overpass-row-used',
    })[row.status] || ''
"""
# Statuses of a pass that's over: "Uplinked" if telecommands were uplinked during
# it, else "Over".
_PAST_STATUSES = ("Over", "Uplinked")

_UTC_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_LOCAL_DATETIME_FORMAT = "%a %Y-%m-%d %H:%M"

# Evaluated in the browser; yields "granted"/"denied"/"default", or
# "insecure"/"unsupported" if the browser won't do notifications here at all.
_NOTIFY_PERMISSION_JS = """
    !window.isSecureContext ? 'insecure'
    : !('Notification' in window) ? 'unsupported'
    : Notification.permission
"""
# `js_handler` for the "Send test notification" button: runs in the browser,
# within the click, since browsers only prompt for permission on a user gesture.
_TEST_NOTIFICATION_JS_HANDLER = """
    async () => {
        let permission = PERMISSION_JS;
        if (permission === 'default') {
            permission = await Notification.requestPermission();
        }
        if (permission === 'granted') {
            new Notification('CTS-SAT-1 test notification', {
                body: 'Browser notifications are working.',
            });
        }
        emit(permission);
    }
""".replace("PERMISSION_JS", _NOTIFY_PERMISSION_JS.strip())
# `js_handler` for a pass's checkbox: asks for permission (within the click)
# the first time a pass is ticked, then passes the event on to the server.
_NOTIFY_TOGGLE_JS_HANDLER = """
    (e) => {
        if (e.value && window.isSecureContext && 'Notification' in window
                && Notification.permission === 'default') {
            Notification.requestPermission();
        }
        emit(e);
    }
"""
_SEND_NOTIFICATION_JS = """
    if (window.isSecureContext && 'Notification' in window
            && Notification.permission === 'granted') {
        new Notification(%s, {body: %s, tag: %s, requireInteraction: true});
    }
"""

_PERMISSION_DESCRIPTIONS = {
    "granted": "Browser notifications are allowed.",
    "denied": (
        "Browser notifications are blocked -- re-allow them in this site's "
        "settings in your browser."
    ),
    "default": (
        "Browser notifications aren't allowed yet -- click "
        '"Send test notification" to allow them.'
    ),
    "insecure": (
        "Browser notifications need the page served over HTTPS (or from localhost)."
    ),
    "unsupported": "This browser doesn't support notifications.",
}


@dataclass(frozen=True, slots=True)
class _PassTcmds:
    """One row of `uplinks.tcmds_uplinked_per_pass` -- see there for each
    field.
    """

    tcmd_count_before: int | None
    tcmd_count_after: int | None
    tcmd_count_delta: int | None
    tcmd_count_is_partial: bool
    pending_tcmd_peak: int | None
    pending_tcmd_peak_at: datetime | None
    distinct_tcmds_pending_peak: int | None
    distinct_tcmds_pending_peak_at: datetime | None


@dataclass(slots=True)
class _Prediction:
    """The last successful prediction this page rendered."""

    tle: overpasses.Tle
    station: overpasses.GroundStation
    passes: list[overpasses.Overpass]
    tcmds: list[_PassTcmds]
    """Per pass."""
    plan: dict[str, tuple[str, dict[str, str]]] | None
    """Each planned pass's `plan_ops.agenda_counts_str` and notes, by
    `plan_ops.pass_key`;
    None if these aren't the plan's passes (not RAO's), or not signed in."""


def _pass_status(p: overpasses.Overpass, now: datetime, tcmds: _PassTcmds) -> str:
    if p.aos <= now < p.los:
        return "In Pass"
    if p.los <= now:
        delta = tcmds.tcmd_count_delta
        return "Uplinked" if delta is not None and delta > 0 else "Over"
    return "Upcoming"


def _time_until_aos_str(p: overpasses.Overpass, now: datetime) -> str:
    return age_str(p.aos, now=now)


def _tcmds_uplinked_str(status: str, tcmds: _PassTcmds) -> str:
    if status not in _PAST_STATUSES and not tcmds.tcmd_count_is_partial:
        return "—"
    delta = tcmds.tcmd_count_delta
    sign = "≥" if tcmds.tcmd_count_is_partial else ""
    return "" if delta is None else f"{sign}{delta:,}"


def _tcmd_counts_str(status: str, tcmds: _PassTcmds) -> str:
    if status not in _PAST_STATUSES and not tcmds.tcmd_count_is_partial:
        return "—"
    before, after = (
        "?" if count is None else f"{count:,}"
        for count in (tcmds.tcmd_count_before, tcmds.tcmd_count_after)
    )
    return f"{before} → {'≥' if tcmds.tcmd_count_is_partial else ''}{after}"


def _peak_str(
    status: str, los: datetime, peak: int | None, peak_at: datetime | None
) -> str:
    if status not in _PAST_STATUSES:
        return "—"
    if peak is None or peak_at is None:
        return "?"
    # The peak can land mid-pass, before LOS.
    sign = "+" if peak_at >= los else "-"
    return f"{peak:,} (LOS {sign} {duration_str(abs(peak_at - los))})"


def _aos_los_local_str(p: overpasses.Overpass, tz: zoneinfo.ZoneInfo) -> str:
    aos, los = p.aos.astimezone(tz), p.los.astimezone(tz)
    return f"{aos:{_LOCAL_DATETIME_FORMAT}} → {los:%H:%M}"


def _direction_str(azimuth_deg: float) -> str:
    return f"{overpasses.compass_direction(azimuth_deg)} ({azimuth_deg:.0f}°)"


def _matching_notify_aos(aos: datetime, notify_aos: list[datetime]) -> datetime | None:
    """The ticked AOS (from `notify_aos`) that `aos` is the same pass as, if
    any.
    """
    for ticked in notify_aos:
        if abs(aos - ticked) <= _NOTIFY_MATCH_TOLERANCE:
            return ticked
    return None


def _due_notifications(
    passes: list[overpasses.Overpass],
    notify_aos: list[datetime],
    lead: timedelta,
    now: datetime,
    already_sent: set[tuple[datetime, str]],
) -> list[tuple[tuple[datetime, str], overpasses.Overpass, str]]:
    """The notifications due at `now`, as `(key, pass, kind)`, where `kind` is
    "lead" (`lead` before AOS) or "aos" (at AOS), and `key` (for
    `already_sent`) stays the same when a re-prediction shifts the pass.
    """
    due: list[tuple[tuple[datetime, str], overpasses.Overpass, str]] = []
    for p in passes:
        ticked = _matching_notify_aos(p.aos, notify_aos)
        if ticked is None:
            continue
        triggers = [("aos", p.aos)]
        if lead > timedelta(0):
            triggers.insert(0, ("lead", p.aos - lead))
        for kind, trigger_at in triggers:
            key = (ticked, kind)
            if key not in already_sent and (
                trigger_at <= now < trigger_at + _NOTIFY_FIRE_WINDOW
            ):
                due.append((key, p, kind))
    return due


def _load_notify_aos() -> list[datetime]:
    return [
        datetime.fromisoformat(s)
        for s in app.storage.user.get(_NOTIFY_AOS_STORAGE_KEY, [])
    ]


def _save_notify_aos(notify_aos: list[datetime]) -> None:
    cutoff = datetime.now(UTC) - _NOTIFY_FORGET_AFTER
    app.storage.user[_NOTIFY_AOS_STORAGE_KEY] = sorted(
        a.isoformat() for a in notify_aos if a >= cutoff
    )


def _pass_rows(
    prediction: _Prediction,
    tz: zoneinfo.ZoneInfo,
    now: datetime,
    notify_aos: list[datetime],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (p, tcmds) in enumerate(
        zip(prediction.passes, prediction.tcmds, strict=True), start=1
    ):
        status = _pass_status(p, now, tcmds)
        key = plan_ops.pass_key(p.aos)
        row = (
            {}
            if prediction.plan is None  # Not even sent to the browser, then.
            else _plan_fields(key, *prediction.plan.get(key, ("", {})))
        )
        rows.append(
            {
                "index": i,
                "notify": _matching_notify_aos(p.aos, notify_aos) is not None,
                "aos_iso": p.aos.isoformat(),
                "aos_ms": int(p.aos.timestamp() * 1000),
                "status": status,
                # Then ticked in the browser (`layout.add_live_times`).
                "time_until_aos": _time_until_aos_str(p, now),
                "aos_utc": p.aos.strftime(_UTC_DATETIME_FORMAT),
                "los_utc": p.los.strftime(_UTC_DATETIME_FORMAT),
                "aos_los_local": _aos_los_local_str(p, tz),
                "duration": duration_str(p.duration),
                "max_elevation": f"{p.max_elevation_deg:.1f}°",
                "direction": (
                    f"{_direction_str(p.aos_azimuth_deg)} → "
                    f"{_direction_str(p.los_azimuth_deg)}"
                ),
                "tcmd_counts": _tcmd_counts_str(status, tcmds),
                "tcmds_uplinked": _tcmds_uplinked_str(status, tcmds),
                "pending_tcmd_peak": _peak_str(
                    status, p.los, tcmds.pending_tcmd_peak, tcmds.pending_tcmd_peak_at
                ),
                "distinct_tcmds_pending_peak": _peak_str(
                    status,
                    p.los,
                    tcmds.distinct_tcmds_pending_peak,
                    tcmds.distinct_tcmds_pending_peak_at,
                ),
            }
            | row
        )
    return rows


def _plan_fields(key: str, counts: str, notes: dict[str, str]) -> dict[str, str]:
    """A pass row's Plan columns; `counts` "" if it has no commands."""
    return {
        "plan_url": plan_ops.pass_url(key),
        "plan": counts or "0 rows",
        "agenda": "\n".join(
            [notes.get("agenda_lock") or plan_ops.AGENDA_LOCK_VALUES[0]]
            + [f"{label}: {notes.get(f) or '-'}" for f, label in _AGENDA_ROLES.items()]
        )
        if counts
        else "",  # Not being planned.
    } | {f: notes.get(f, "") for f in _CLAMPED_NOTES}


def _passes_table(
    prediction: _Prediction,
    on_notify_toggle: events.Handler[events.GenericEventArguments] | None,
    title: str | None = None,
    *,
    compact: bool = False,
) -> ui.table | None:
    """The passes table; without `on_notify_toggle`, no Notify column, and
    `compact`, no extra-columns switch (`_EXTRA_COLUMNS` always hidden),
    pagination bar or legend footer.
    """
    station = prediction.station
    tz = zoneinfo.ZoneInfo(station.timezone)
    now = datetime.now(UTC)

    # Compact, padded like the cards around it (on the Beacon Data page).
    with ui.card().classes("w-full" if compact else "w-full p-2 gap-2"):
        with ui.row().classes("w-full items-center justify-between") as title_row:
            ui.label(title or f"Uplink Overpasses over {station.name}").classes(
                "text-lg font-bold"
            )

        if not prediction.passes:
            ui.label("No passes in the selected window.").classes(
                "text-caption text-grey mt-2"
            )
            return None

        columns = [
            {"name": "status", "label": "Status", "field": "status"},
            {
                "name": "max_elevation",
                "label": "Max Elevation",
                "field": "max_elevation",
                "align": "right",
            },
            {
                "name": "time_until_aos",
                "label": "Time Until AOS",
                "field": "time_until_aos",
                "align": "right",
            },
            {
                "name": "aos_los_local",
                "label": f"AOS → LOS ({tz.key})",
                "field": "aos_los_local",
            },
            {"name": "aos_utc", "label": "AOS (UTC)", "field": "aos_utc"},
            {"name": "los_utc", "label": "LOS (UTC)", "field": "los_utc"},
            {"name": "duration", "label": "Duration", "field": "duration"},
            {
                "name": "direction",
                "label": "Direction (AOS → LOS)",
                "field": "direction",
            },
            {
                "name": "tcmd_counts",
                "label": "Total TCMDs (Before → After)",
                "field": "tcmd_counts",
                "align": "right",
                # The table is min-content wide (see _TABLE_CSS): without this
                # the header wraps a word a line.
                "headerStyle": "min-width: 8rem",
                "style": "white-space: nowrap",
            },
            {
                "name": "tcmds_uplinked",
                "label": "TCMDs Uplinked",
                "field": "tcmds_uplinked",
                "align": "right",
            },
            {
                "name": "pending_tcmd_peak",
                "label": "Pending TCMD Count (Peak)",
                "field": "pending_tcmd_peak",
                "align": "right",
            },
            {
                "name": "distinct_tcmds_pending_peak",
                "label": "Distinct Pending TCMDs (Peak)",
                "field": "distinct_tcmds_pending_peak",
                "align": "right",
            },
        ]
        if prediction.plan is not None:  # Signed in, and the plan's station.
            columns += [
                {
                    "name": "plan",
                    "label": "Plan",
                    "field": "plan",
                    "style": "min-width: 10rem",
                },
                {
                    "name": "agenda",
                    "label": "Agenda",
                    "field": "agenda",
                    "style": "min-width: 13rem",
                },
                *(
                    {
                        "name": f,
                        "label": label,
                        "field": f,
                        # Wide enough to read, not a word a line (see _TABLE_CSS).
                        "style": "min-width: 14rem",
                    }
                    for f, label in plan_ops.PASS_NOTE_FIELDS.items()
                    if f in _CLAMPED_NOTES
                ),
            ]
        if on_notify_toggle is not None:
            columns.append({"name": "notify", "label": "Notify", "field": "notify"})
        group = ""
        for column in columns:
            column.setdefault("align", "left")  # Quasar right-aligns by default.
            column["group"] = group = _COLUMN_GROUPS.get(column["name"], group)
        table = (
            ui.table(
                columns=columns,
                rows=_pass_rows(prediction, tz, now, _load_notify_aos()),
                row_key="index",
                pagination=0,
            )
            .classes(
                "w-full overpass-table" + (" overpass-table-compact" if compact else "")
            )
            .props("dense" + (" hide-bottom" if compact else ""))
        )
        table.props(f":table-row-class-fn={json.dumps(_ROW_CLASS_FN.strip())}")

        def _show_extra_columns() -> None:
            show = not compact and app.storage.user.get(
                _SHOW_EXTRA_COLUMNS_STORAGE_KEY, False
            )
            table.props["visible-columns"] = [
                c["name"] for c in columns if show or c["name"] not in _EXTRA_COLUMNS
            ]

        if not compact:
            with title_row:
                ui.switch(
                    "Show Duration and Direction", on_change=_show_extra_columns
                ).props("dense").bind_value(
                    app.storage.user, _SHOW_EXTRA_COLUMNS_STORAGE_KEY
                )
        _show_extra_columns()
        # A group's header spans its visible columns: computed in the browser.
        table.add_slot(
            "header",
            r"""
                <q-tr class="group-row">
                    <template v-for="(col, i) in props.cols" :key="col.name">
                        <q-th
                            v-if="i === 0 || props.cols[i - 1].group !== col.group"
                            :colspan="props.cols.filter(
                                c => c.group === col.group).length"
                            class="text-center text-weight-bold"
                            :class="{ 'group-divider': i }"
                        >{{ col.group }}</q-th>
                    </template>
                </q-tr>
                <q-tr :props="props">
                    <q-th v-for="col in props.cols" :key="col.name" :props="props">
                        {{ col.label }}
                    </q-th>
                </q-tr>
            """,
        )
        # Its lock status (the first line) in bold.
        table.add_slot(
            "body-cell-agenda",
            r"""
                <q-td :props="props">
                    <div v-for="(line, i) in props.value.split('\n')" :key="i"
                        :class="{ 'text-weight-bold': i === 0 }">{{ line }}</div>
                </q-td>
            """,
        )
        for f in _CLAMPED_NOTES:
            table.add_slot(
                f"body-cell-{f}",
                r"""
                    <q-td :props="props">
                        <div class="note-clamp" :title="props.value"
                            >{{ props.value }}</div>
                    </q-td>
                """,
            )
        table.add_slot(
            "body-cell-status",
            r"""
                <q-td :props="props">
                    <q-badge :color="{
                        'In Pass': 'positive',
                        'Upcoming': 'primary',
                        'Over': 'grey',
                        'Uplinked': 'teal',
                    }[props.value] || 'grey'">
                        {{ props.value }}
                    </q-badge>
                </q-td>
            """,
        )
        # Ticked in the browser (`layout.add_live_times`).
        table.add_slot(
            "body-cell-time_until_aos",
            r"""
                <q-td :props="props">
                    <span class="live-age" :data-ms="props.row.aos_ms"
                        >{{ props.value }}</span>
                </q-td>
            """,
        )
        table.add_slot(
            "body-cell-plan",
            r"""
                <q-td :props="props">
                    <a v-if="props.row.plan_url" :href="props.row.plan_url"
                        class="text-primary" style="white-space: pre-line"
                        >{{ props.value }}</a>
                </q-td>
            """,
        )
        table.add_slot(
            "body-cell-notify",
            r"""
                <q-td :props="props" auto-width>
                    <q-checkbox
                        dense
                        :model-value="props.value"
                        :disable="['Over', 'Uplinked'].includes(props.row.status)"
                        @update:model-value="value => $parent.$emit(
                            'notify_toggle', {aos: props.row.aos_iso, value}
                        )"
                    />
                </q-td>
            """,
        )
        if on_notify_toggle is not None:
            table.on(
                "notify_toggle", on_notify_toggle, js_handler=_NOTIFY_TOGGLE_JS_HANDLER
            )
        if not compact:
            _passes_footer(prediction, now)
    return table


def _passes_footer(prediction: _Prediction, now: datetime) -> None:
    """Pass counts, and a legend for the status colours."""
    n_done = sum(p.los <= now for p in prediction.passes)
    with ui.row().classes("items-center gap-4 mt-2 text-caption text-grey"):
        ui.label(
            f"{len(prediction.passes):,} pass(es): {n_done:,} past, "
            f"{len(prediction.passes) - n_done:,} in pass or upcoming."
        )
        for color, label in [
            ("teal", "Uplinked (TCMDs sent)"),
            ("grey", "Over"),
            ("positive", "In Pass"),
            ("primary", "Upcoming"),
        ]:
            with ui.row().classes("items-center gap-1"):
                ui.icon("square", color=color, size="xs")
                ui.label(label)


def _tle_card(prediction: _Prediction) -> None:
    tle = prediction.tle
    now = datetime.now(UTC)
    with ui.card().classes("w-full"):
        ui.label("TLE (from the TLE History)").classes("text-lg font-bold")
        ui.label(
            f"{tle.name} -- epoch {tle.epoch:%Y-%m-%d %H:%M:%S} UTC "
            f"({duration_str(now - tle.epoch)} old), source: Space-Track.org "
            "(via the pipeline's TLE history)."
        ).classes("text-caption text-grey")
        ui.code("\n".join(tle.lines()), language="text").classes("w-full")


def _tcmds_per_pass(
    parquet_path: Path, passes: list[overpasses.Overpass]
) -> list[_PassTcmds]:
    if not passes:
        return []
    per_pass = uplinks.tcmds_uplinked_per_pass(
        uplinks.load_beacon_tcmd_counts(parquet_path, first_aos=passes[0].aos),
        pl.DataFrame(
            {"aos": [p.aos for p in passes], "los": [p.los for p in passes]},
            schema={"aos": pl.Datetime("us", "UTC"), "los": pl.Datetime("us", "UTC")},
        ),
    )
    return [
        _PassTcmds(*row)
        for row in per_pass.select(
            "tcmd_count_before",
            "tcmd_count_after",
            "tcmd_count_delta",
            "tcmd_count_is_partial",
            "pending_tcmd_peak",
            "pending_tcmd_peak_at",
            "distinct_tcmds_pending_peak",
            "distinct_tcmds_pending_peak_at",
        ).iter_rows()
    ]


def _fetch_and_predict(  # noqa: PLR0913
    data_dir: Path,
    norad_id: str,
    station: overpasses.GroundStation,
    start: datetime,
    end: datetime,
    *,
    min_max_elevation_deg: float,
    with_plan: bool,
) -> _Prediction:
    """Blocking -- run it via `run.io_bound`.

    AOS/LOS are always the horizon crossings; `min_max_elevation_deg` only
    filters out passes that never get that high. The telecommand counts are
    worked out over every pass first, so a hidden low pass still keeps its
    neighbours from counting its telecommands.
    """
    tle = overpasses.load_latest_tle(data_dir, norad_id)
    passes = overpasses.cached_overpasses(tle, station, start, end)
    tcmds = _tcmds_per_pass(data_dir / step_5_pipeline.OUTPUT_FILENAME, passes)
    shown = [
        (p, t)
        for p, t in zip(passes, tcmds, strict=True)
        if p.max_elevation_deg >= min_max_elevation_deg
    ]
    return _Prediction(
        tle=tle,
        station=station,
        passes=[p for p, _ in shown],
        tcmds=[t for _, t in shown],
        plan=(
            _load_plan(data_dir / plan_ops.DB_FILENAME)
            if with_plan
            and station == overpasses.RAO
            and norad_id == overpasses.DEFAULT_NORAD_ID
            else None
        ),
    )


def _load_plan(db: Path) -> dict[str, tuple[str, dict[str, str]]]:
    """The live plan's counts and notes per pass (see `_Prediction`)."""
    if not db.exists():
        return {}
    store = plan_ops.PlanOpsStore(db)
    notes = store.list_pass_notes()
    by_aos: dict[str, list[dict[str, Any]]] = {}
    for c in store.list_commands():
        if c["uplink_aos"]:
            by_aos.setdefault(c["uplink_aos"], []).append(c)
    return {
        aos: (
            plan_ops.agenda_counts_str(
                by_aos[aos], plan_ops.parse_stored_time(aos), sep="\n"
            )
            if aos in by_aos
            else "",
            notes.get(aos, {}),
        )
        for aos in by_aos.keys() | notes.keys()
    }


def _send_notification(
    prediction: _Prediction, p: overpasses.Overpass, kind: str
) -> None:
    tz = zoneinfo.ZoneInfo(prediction.station.timezone)
    now = datetime.now(UTC)
    where = f"{prediction.tle.name} over {prediction.station.name}"
    title = (
        f"{where}: AOS now"
        if kind == "aos"
        else f"{where}: AOS in {duration_str(p.aos - now)}"
    )
    body = (
        f"AOS {p.aos.astimezone(tz):%H:%M:%S %Z}, "
        f"LOS {p.los.astimezone(tz):%H:%M:%S %Z} "
        f"({duration_str(p.duration)}), max elevation "
        f"{p.max_elevation_deg:.1f}°, "
        f"{overpasses.compass_direction(p.aos_azimuth_deg)} → "
        f"{overpasses.compass_direction(p.los_azimuth_deg)}."
    )
    ui.run_javascript(
        _SEND_NOTIFICATION_JS
        % (json.dumps(title), json.dumps(body), json.dumps(f"overpass-{kind}"))
    )
    # Also shown in the page, in case browser notifications aren't allowed.
    ui.notify(f"{title}. {body}", type="info", timeout=0, close_button=True)


def build_overpasses_page(data_dir: Path, users_file: Path) -> None:  # noqa: C901, PLR0915
    default = overpasses.RAO
    state: dict[str, _Prediction | None] = {"prediction": None}
    tables: dict[str, ui.table | None] = {"passes": None}
    sent_notifications: set[tuple[datetime, str]] = set()
    app.storage.user.setdefault(_NOTIFY_LEAD_STORAGE_KEY, DEFAULT_NOTIFY_LEAD_MIN)
    ui.add_css(_ROW_CSS + _TABLE_CSS)
    add_live_times()

    with page_shell().classes(remove="gap-4 p-4", add="gap-2 px-4 py-2"):
        with ui.row().classes("w-full items-start no-wrap gap-4"):
            ui.label("Overpasses").classes("text-2xl font-bold")
            settings = ui.expansion("Prediction settings", icon="tune", value=False)
        with settings.classes("grow border rounded").props("dense dense-toggle"):
            with ui.row().classes("gap-4 flex-wrap items-end"):
                norad_id = ui.input(
                    "Satellite NORAD ID", value=overpasses.DEFAULT_NORAD_ID
                ).classes("w-36")
                station_name = ui.input("Station", value=default.name).classes("w-28")
                latitude = ui.number(
                    "Latitude (°N)",
                    value=default.latitude_deg,
                    min=-90,
                    max=90,
                    format="%.4f",
                ).classes("w-32")
                longitude = ui.number(
                    "Longitude (°E)",
                    value=default.longitude_deg,
                    min=-180,
                    max=180,
                    format="%.4f",
                ).classes("w-32")
                altitude = ui.number(
                    "Altitude (m)", value=default.altitude_m, format="%.0f"
                ).classes("w-28")
                timezone = ui.select(
                    sorted(zoneinfo.available_timezones()),
                    label="Local time zone",
                    value=default.timezone,
                    with_input=True,
                ).classes("w-56")
                days_back = ui.number(
                    "Days back",
                    value=DEFAULT_DAYS_BACK,
                    min=0,
                    max=14,
                    step=1,
                ).classes("w-28")
                days_ahead = ui.number(
                    "Days ahead", value=DEFAULT_DAYS_AHEAD, min=0.1, max=14, step=1
                ).classes("w-28")
                min_elevation = ui.number(
                    "Min elevation (°)",
                    value=DEFAULT_MIN_ELEVATION_DEG,
                    min=0,
                    max=90,
                    step=1,
                ).classes("w-32")

            def _reset_station() -> None:
                station_name.value = default.name
                latitude.value = default.latitude_deg
                longitude.value = default.longitude_deg
                altitude.value = default.altitude_m
                timezone.value = default.timezone

            with ui.row().classes("gap-2 mt-2"):
                predict_button = ui.button("Predict", icon="satellite_alt")
                ui.button(
                    f"Reset to {default.name}",
                    icon="restart_alt",
                    on_click=_reset_station,
                ).props("flat")

        error_label = ui.label("").classes("text-negative")
        results = ui.column().classes("w-full gap-4")

        with ui.card().classes("w-full"):
            ui.label("Notifications").classes("text-lg font-bold")
            with ui.row().classes("gap-4 flex-wrap items-center mt-2"):
                ui.number(
                    "Minutes before AOS", min=0, max=120, step=1, format="%.0f"
                ).bind_value(app.storage.user, _NOTIFY_LEAD_STORAGE_KEY).classes("w-40")
                test_button = ui.button(
                    "Send test notification", icon="notifications"
                ).props("outline")
                permission_label = ui.label("").classes("text-caption")

    def _show_permission(permission: str) -> None:
        permission_label.text = _PERMISSION_DESCRIPTIONS.get(
            permission, f"Browser notification permission: {permission}."
        )
        permission_label.classes(
            replace="text-caption "
            + ("text-positive" if permission == "granted" else "text-warning")
        )

    async def _refresh_permission() -> None:
        _show_permission(str(await ui.run_javascript(_NOTIFY_PERMISSION_JS)))

    def _on_test_notification(e: events.GenericEventArguments) -> None:
        permission = str(e.args)
        _show_permission(permission)
        if permission != "granted":
            ui.notify(
                _PERMISSION_DESCRIPTIONS.get(permission, permission), type="warning"
            )

    def _on_notify_toggle(e: events.GenericEventArguments) -> None:
        aos = datetime.fromisoformat(e.args["aos"])
        notify_aos = [
            a for a in _load_notify_aos() if abs(a - aos) > _NOTIFY_MATCH_TOLERANCE
        ]
        if e.args["value"]:
            notify_aos.append(aos)
        _save_notify_aos(notify_aos)
        table = tables["passes"]
        if table is not None:
            for row in table.rows:
                if row["aos_iso"] == e.args["aos"]:
                    row["notify"] = bool(e.args["value"])
            table.update()
        ui.timer(0.0, _refresh_permission, once=True)

    def _check_notifications() -> None:
        prediction = state["prediction"]
        if prediction is None:
            return
        lead_min = app.storage.user.get(_NOTIFY_LEAD_STORAGE_KEY)
        lead = timedelta(minutes=float(lead_min or 0.0))
        for key, p, kind in _due_notifications(
            prediction.passes,
            _load_notify_aos(),
            lead,
            datetime.now(UTC),
            sent_notifications,
        ):
            sent_notifications.add(key)
            _send_notification(prediction, p, kind)

    def _refresh_pass_countdowns(prediction: _Prediction) -> None:
        table = tables["passes"]
        if table is None:
            return
        now = datetime.now(UTC)
        changed = False
        for row, p, tcmds in zip(
            table.rows, prediction.passes, prediction.tcmds, strict=True
        ):
            # A pass that's ended since the prediction has no counts (or only
            # partial ones) until the next one loads newer beacons.
            status = _pass_status(p, now, tcmds)
            # Not Time Until AOS: the browser ticks it (`layout.add_live_times`).
            fresh = {
                "status": status,
                "tcmd_counts": _tcmd_counts_str(status, tcmds),
                "tcmds_uplinked": _tcmds_uplinked_str(status, tcmds),
                "pending_tcmd_peak": _peak_str(
                    status, p.los, tcmds.pending_tcmd_peak, tcmds.pending_tcmd_peak_at
                ),
                "distinct_tcmds_pending_peak": _peak_str(
                    status,
                    p.los,
                    tcmds.distinct_tcmds_pending_peak,
                    tcmds.distinct_tcmds_pending_peak_at,
                ),
            }
            if any(row[k] != v for k, v in fresh.items()):
                row.update(fresh)
                changed = True
        if changed:
            table.update()

    def _update_status() -> None:
        prediction = state["prediction"]
        if prediction is not None:
            _refresh_pass_countdowns(prediction)
        _check_notifications()

    async def _predict() -> None:
        error_label.text = ""
        sat_id = (norad_id.value or "").strip()
        if (
            not sat_id
            or not timezone.value
            or latitude.value is None
            or longitude.value is None
            or altitude.value is None
        ):
            error_label.text = "Fill in every prediction setting first."
            return
        station = overpasses.GroundStation(
            name=(station_name.value or "").strip() or "Station",
            latitude_deg=float(latitude.value),
            longitude_deg=float(longitude.value),
            altitude_m=float(altitude.value),
            timezone=timezone.value,
        )
        now = datetime.now(UTC)
        start = now - timedelta(days=float(days_back.value or 0.0))
        end = now + timedelta(days=float(days_ahead.value or DEFAULT_DAYS_AHEAD))

        results.clear()
        with results, ui.row().classes("items-center gap-2 p-2"):
            ui.spinner(size="md")
            ui.label("Loading TLE and predicting passes...")
        predict_button.disable()
        try:
            prediction = await run.io_bound(
                _fetch_and_predict,
                data_dir,
                sat_id,
                station,
                start,
                end,
                min_max_elevation_deg=float(min_elevation.value or 0.0),
                with_plan=signed_in_user(users_file) is not None,
            )
        except (OSError, LookupError, ValueError, RuntimeError) as e:
            logger.exception("Overpass prediction failed")
            results.clear()
            error_label.text = f"Prediction failed: {e}"
            return
        finally:
            predict_button.enable()
        if prediction is None:  # Only when the server's shutting down.
            return

        state["prediction"] = prediction
        results.clear()
        with results:
            tables["passes"] = _passes_table(prediction, _on_notify_toggle)
            _tle_card(prediction)
        _update_status()

    test_button.on(
        "click", _on_test_notification, js_handler=_TEST_NOTIFICATION_JS_HANDLER
    )
    predict_button.on_click(_predict)
    ui.timer(COUNTDOWN_REFRESH_INTERVAL_SEC, _update_status)
    ui.timer(0.0, _predict, once=True)
    ui.timer(0.0, _refresh_permission, once=True)
