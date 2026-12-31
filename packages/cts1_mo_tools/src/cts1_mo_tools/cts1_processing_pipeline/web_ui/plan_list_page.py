"""The Plan List page: every RAO uplink pass in the (live) plan -- those
with rows or notes, never ones only predicted -- newest first: its times, peak,
Agenda lock, people, summary, notes and agenda counts; above them, a timeline
of each agenda: its uplink window, then when its commands run. Sign-in only,
as the Plan page, whose sign-in it shows.

Passes are re-predicted from the TLE current at each (`passes_at`).
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = [
    "PLAN_LIST_PATH",
    "build_plan_list_page",
    "pass_rows",
    "reboots",
    "timeline_option",
]

import html
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003 -- tyro needs this at runtime elsewhere
from typing import Any, Final
from zoneinfo import ZoneInfo

from nicegui import run, ui

from cts1_mo_tools.time_str import age_str, duration_str

from . import overpasses, plan_ops, satellite_events
from .layout import add_live_times, page_shell, search_by_words
from .plan_auth import signed_in_user
from .plan_ops_page import build_login, passes_at

PLAN_LIST_PATH: Final = "/plan-list"

_LOCK_COLORS: Final = {
    "In Design": "grey",
    "Locked - Pending Review": "orange-8",
    "Locked - Ready to Send": "primary",
    "Locked - As Sent": "positive",
    "Locked - Planned, Not Sent": "negative",
    "Locked - Pass Skipped": "blue-grey",
}
"""Each Agenda lock's badge colour (Quasar's), by its stage."""
assert _LOCK_COLORS.keys() == set(plan_ops.AGENDA_LOCK_VALUES)

_NOTES: Final = ("summary", "notes")
"""The note columns cut to a few lines (see `_CSS`)."""

_CSS = """
    .plan-list thead th { white-space: normal; }
    /* Long notes: their first lines, then "…"; all of it on hover. */
    .plan-list .note-clamp {
        display: -webkit-box;
        -webkit-box-orient: vertical;
        -webkit-line-clamp: 3;
        overflow: hidden;
        white-space: pre-wrap;
        min-width: 16rem;
        max-width: 28rem;
    }
"""


def build_plan_list_page(data_dir: Path, users_file: Path) -> None:
    with page_shell():
        if signed_in_user(users_file) is None:
            build_login(users_file)
            return
        _build_table(data_dir)


def pass_rows(data_dir: Path, now: datetime) -> list[dict[str, Any]]:
    """A table row per uplink pass in the live plan (with rows or notes).

    Blocking -- run it via `run.io_bound`.
    """
    db = data_dir / plan_ops.DB_FILENAME
    if not db.exists():
        return []
    store = plan_ops.PlanOpsStore(db)
    notes = store.list_pass_notes()
    by_aos: dict[str, list[dict[str, Any]]] = {}
    for c in store.list_commands():
        if c["uplink_aos"]:
            by_aos.setdefault(c["uplink_aos"], []).append(c)
    keys = by_aos.keys() | notes.keys()
    passes = passes_at(data_dir, keys)
    tz = ZoneInfo(overpasses.RAO.timezone)
    rows = []
    for key in keys:
        p = passes.get(key)
        aos = p.aos if p else plan_ops.parse_stored_time(key)
        note = notes.get(key, {})
        commands = by_aos.get(key, [])
        # As the agenda download builds it: from the stored key.
        try:
            actions, exec_, uplink = plan_ops.agenda_tcmd_counts(
                commands, plan_ops.parse_stored_time(key)
            )
            error = ""
        except ValueError as exc:
            actions = exec_ = uplink = None  # Shown "?", `error` on hover.
            error = f"The agenda has an error: {exc}"
        rows.append(
            {
                "key": key,
                "url": plan_ops.pass_url(key),
                "status": (
                    "Upcoming"
                    if aos > now
                    else "In progress"
                    if p and now <= p.los
                    else "Past"
                ),
                "aos": f"{aos:%Y-%m-%d %H:%M}Z",
                "aos_ms": int(aos.timestamp() * 1000),
                "until": age_str(aos, now=now),  # Then ticked by `add_live_times`.
                "local": f"{aos.astimezone(tz):%a %Y-%m-%d %H:%M}",
                "los": f"{p.los:%H:%M}Z" if p else "?",
                "duration": duration_str(p.duration) if p else "?",
                "max_elevation": round(p.max_elevation_deg) if p else None,
                **{
                    f: note.get(f, "").strip()
                    or (plan_ops.AGENDA_LOCK_VALUES[0] if f == "agenda_lock" else "")
                    for f in plan_ops.PASS_NOTE_FIELDS
                },
                "lock_color": _LOCK_COLORS.get(
                    note.get("agenda_lock", "").strip()
                    or plan_ops.AGENDA_LOCK_VALUES[0],
                    "grey",
                ),
                "rows": len(commands),
                "actions": actions,
                "exec": exec_,
                "uplink": uplink,
                "agenda_error": error,
                "uplink_ms": [_ms(p.aos), _ms(p.los)] if p else None,
                **_timeline_items(commands),
            }
        )
    return rows


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _timeline_items(commands: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """`commands`' runs for the timeline: `intervals` as `[start_ms, end_ms,
    tip]`, `singles` as `[ms, tip]` (one per time, its commands together).
    "At once" ones (run on receipt) aren't placed; unreadable times neither
    (the agenda's error says so).
    """
    intervals: list[Any] = []
    singles: dict[datetime, list[str]] = {}
    for c in commands:
        cmd = html.escape(c["telecommand"])
        if c["tsexec_start"].strip() in {"", "0", "past"}:
            continue
        try:
            start = plan_ops.parse_stored_time(c["tsexec_start"])
            if c["mode"].strip().lower() == "interval":
                end = plan_ops.parse_stored_time(c["tsexec_end"])
                tip = (
                    f"<b>Interval</b>, every {html.escape(c['interval'])}<br>"
                    f"{start:%Y-%m-%d %H:%M:%S} → {end:%Y-%m-%d %H:%M:%S}Z<br>{cmd}"
                )
                intervals.append([_ms(start), _ms(end), tip])
            else:
                singles.setdefault(start, []).append(cmd)
        except ValueError:
            continue
    return {
        "intervals": intervals,
        "singles": [
            [_ms(t), f"<b>Single</b> {t:%Y-%m-%d %H:%M:%S}Z<br>{'<br>'.join(cmds)}"]
            for t, cmds in singles.items()
        ],
    }


def reboots(data_dir: Path) -> list[list[Any]]:
    """Every OBC and EPS reboot in the Satellite Events data, as `[ms, tip]`
    at its estimated time. Blocking -- run it via `run.io_bound`.
    """
    events = satellite_events.load_events(data_dir)
    if events.is_empty():
        return []
    out = []
    for r in events.to_dicts():
        kind = str(r["event_type"])
        if kind not in {"OBC Reboot", "EPS Reboot"}:
            continue
        reason = (
            r["obc_reboot_reason"] if kind == "OBC Reboot" else r["eps_reboot_reason"]
        )
        tip = f"<b>{kind}</b> ~{r['estimated_event_at']:%Y-%m-%d %H:%M:%S}Z"
        if reason:
            tip += f"<br>Reason: {html.escape(str(reason))}"
        out.append([_ms(r["estimated_event_at"]), tip])
    return out


TIMELINE_PAST_STEP: Final = 5
"""Past passes the timeline shows at first, and each +/- adds or takes away."""

_JS_RECT = """(params, api) => {
    const a = api.coord([api.value(0), api.value(2)]);
    const b = api.coord([api.value(1), api.value(2)]);
    const h = api.size([0, 1])[1] * %s;
    return {type: 'rect', style: api.style(), shape:
        {x: a[0], y: a[1] - h / 2, width: Math.max(b[0] - a[0], 2), height: h}};
}"""
_JS_DOT = """(params, api) => {
    const a = api.coord([api.value(0), api.value(2)]);
    return {type: 'circle', style: api.style(), shape: {cx: a[0], cy: a[1], r: 4}};
}"""


def timeline_option(
    rows: list[dict[str, Any]],
    now: datetime,
    past: int,
    reboot_times: list[list[Any]],
) -> dict[str, Any]:
    """The ECharts option for `pass_rows`' timeline: a line per agenda (newest
    on top) -- the last `past` past passes and every one not yet past -- its
    uplink window, interval spans and single runs, with a tooltip of the
    commands; and a vertical line at each of `reboots`' in that time. The
    time axis fits the passes and `now`.
    """
    rows = sorted(rows, key=lambda r: r["aos_ms"])
    done = [r for r in rows if r["status"] == "Past"]
    rows = done[max(len(done) - past, 0) :] + [r for r in rows if r["status"] != "Past"]
    data: dict[str, list[Any]] = {"Uplink window": [], "Interval": [], "Single": []}
    for y, r in enumerate(rows):
        if r["uplink_ms"]:
            tip = f"<b>Uplink window</b><br>{r['aos']} → {r['los']}"
            data["Uplink window"].append({"value": [*r["uplink_ms"], y], "tip": tip})
        for start, end, tip in r["intervals"]:
            data["Interval"].append({"value": [start, end, y], "tip": tip})
        for t, tip in r["singles"]:
            data["Single"].append({"value": [t, t, y], "tip": tip})
    times = [
        _ms(now),
        *(t for name in data for d in data[name] for t in d["value"][:2]),
    ]
    shown_reboots = [
        {"xAxis": t, "tip": tip}
        for t, tip in reboot_times
        if min(times) <= t <= max(times)
    ]
    style = {
        "Uplink window": ("#43a047", _JS_RECT % 0.8),
        "Interval": ("#1976d2", _JS_RECT % 0.4),
        "Single": ("#f57c00", _JS_DOT),
        "Reboot": ("#6a1b9a", _JS_DOT),  # No data: its `markLine`s only.
    }
    data["Reboot"] = []
    return {
        "animation": False,
        "useUTC": True,
        "grid": {"left": 150, "right": 30, "top": 30, "bottom": 30},
        "legend": {"top": 0},
        "tooltip": {"trigger": "item", ":formatter": "p => p.data.tip"},
        # Set, as ECharts fits only the data, not `markLine`s like "now".
        "xAxis": {"type": "time", "min": min(times), "max": max(times)},
        "yAxis": {
            "type": "category",
            "data": [r["aos"] for r in rows],
            "name": "Uplink pass (AOS, UTC)",
            "nameLocation": "middle",
            "nameGap": 130,
        },
        "series": [
            {
                "name": name,
                "type": "custom",
                "clip": True,
                "encode": {"x": [0, 1], "y": 2},
                "itemStyle": {"color": color},
                ":renderItem": js,
                "data": data[name],
            }
            | (
                {
                    "markLine": {
                        "silent": True,
                        "symbol": "none",
                        "label": {"formatter": "now"},
                        "lineStyle": {"color": "#c62828"},
                        "data": [{"xAxis": _ms(now)}],
                    }
                }
                if name == "Single"
                else {
                    "markLine": {
                        "symbol": "none",
                        "label": {"show": False},
                        "lineStyle": {"color": color, "type": "solid", "width": 2},
                        "tooltip": {":formatter": "p => p.data.tip"},
                        "data": shown_reboots,
                    }
                }
                if name == "Reboot"
                else {}
            )
            for name, (color, js) in style.items()
        ],
    }


def _column(name: str, label: str, **kwargs: Any) -> dict[str, Any]:
    return {"name": name, "label": label, "field": name, "align": "left"} | kwargs


_NOWRAP: Final = {"style": "white-space: nowrap"}

_COLUMNS: Final = [
    _column("status", "Status", sortable=True),
    _column("aos", "AOS (UTC)", sortable=True, **_NOWRAP),
    # Sorted by AOS; shows `until` (see its slot).
    _column("until", "Until / Since AOS", field="aos_ms", sortable=True, **_NOWRAP),
    _column("local", "AOS (local)", **_NOWRAP),
    _column("los", "LOS", **_NOWRAP),
    _column("duration", "Duration", **_NOWRAP),
    _column("max_elevation", "Peak (°)", sortable=True, align="right"),
    *(
        _column(f, label, sortable=f not in _NOTES)
        | (_NOWRAP if f == "agenda_lock" else {})
        for f, label in plan_ops.PASS_NOTE_FIELDS.items()
    ),
    _column("rows", "Rows", sortable=True, align="right"),
    _column("actions", "Distinct actions", sortable=True, align="right"),
    _column("exec", "Exec TCMDs", sortable=True, align="right"),
    _column("uplink", "Uplink TCMDs", sortable=True, align="right"),
]


def _build_table(data_dir: Path) -> None:
    ui.add_css(_CSS)
    add_live_times()
    with ui.row().classes("w-full items-center gap-4"):
        ui.label("Plan List").classes("text-h5")
        ui.label(
            "Every RAO uplink pass in the plan, newest "
            "first. Click a pass's AOS to open it on the Plan page."
        ).classes("text-gray-600")
        ui.space()
        search = (
            ui.input(placeholder="Search…").props("dense clearable").classes("w-64")
        )
        with search.add_slot("prepend"):
            ui.icon("search")
    past = TIMELINE_PAST_STEP
    reboot_times: list[list[Any]] = []
    with ui.card().classes("w-full"):
        with ui.row().classes("items-center gap-2"):
            less = ui.button(icon="remove").props("dense flat round")
            past_label = ui.label()
            more = ui.button(icon="add").props("dense flat round")
        timeline = ui.echart({}).classes("w-full")

    def _draw_timeline(by: int = 0) -> None:
        nonlocal past
        total = sum(r["status"] == "Past" for r in table.rows)
        past = min(max(past + by, 0), total)
        option = timeline_option(table.rows, datetime.now(UTC), past, reboot_times)
        timeline.options.update(option)
        timeline.style(f"height: {80 + 28 * max(len(option['yAxis']['data']), 1)}px")
        timeline.update()
        past_label.text = (
            f"All {total} past passes" if past >= total else f"Last {past} past passes"
        ) + ", and any upcoming"
        more.set_enabled(past < total)
        less.set_enabled(past > 0)

    less.on_click(lambda: _draw_timeline(-TIMELINE_PAST_STEP))
    more.on_click(lambda: _draw_timeline(TIMELINE_PAST_STEP))
    table = ui.table(
        columns=_COLUMNS,
        rows=[],
        row_key="key",
        pagination={"rowsPerPage": 50, "sortBy": "aos", "descending": True},
    ).classes("w-full plan-list")
    table.props("dense wrap-cells :rows-per-page-options=[25,50,100,0] loading")
    search.bind_value(table, "filter")
    search_by_words(table)
    table.add_slot(
        "body-cell-aos",
        r"""
            <q-td :props="props">
                <a :href="props.row.url" class="text-primary">{{ props.value }}</a>
            </q-td>
        """,
    )
    table.add_slot(
        "body-cell-until",
        r"""
            <q-td :props="props">
                <span class="live-age" :data-ms="props.row.aos_ms"
                    >{{ props.row.until }}</span>
            </q-td>
        """,
    )
    table.add_slot(
        "body-cell-status",
        r"""
            <q-td :props="props">
                <q-badge :color="{Upcoming: 'primary', 'In progress': 'positive'}
                    [props.value] || 'grey'" :label="props.value" />
            </q-td>
        """,
    )
    table.add_slot(
        "body-cell-agenda_lock",
        r"""
            <q-td :props="props">
                <q-badge :color="props.row.lock_color" :label="props.value" />
            </q-td>
        """,
    )
    for f in _NOTES:
        table.add_slot(
            f"body-cell-{f}",
            r"""
                <q-td :props="props">
                    <div class="note-clamp" :title="props.value"
                        >{{ props.value }}</div>
                </q-td>
            """,
        )
    for f in ("actions", "exec", "uplink"):
        table.add_slot(
            f"body-cell-{f}",
            r"""
                <q-td :props="props">
                    <span v-if="props.value === null" class="text-negative"
                        :title="props.row.agenda_error">?</span>
                    <template v-else>{{ props.value }}</template>
                </q-td>
            """,
        )

    async def _load() -> None:
        nonlocal reboot_times
        rows = await run.io_bound(pass_rows, data_dir, datetime.now(UTC))
        reboot_times = await run.io_bound(reboots, data_dir) or []
        table.rows = rows or []
        _draw_timeline()
        table.props(remove="loading")
        table.update()

    ui.timer(0, _load, once=True)
