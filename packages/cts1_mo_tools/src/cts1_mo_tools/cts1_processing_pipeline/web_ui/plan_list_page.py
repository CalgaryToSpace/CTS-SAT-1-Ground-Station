"""The Plan List page: every RAO uplink pass in the (live) plan -- those
with rows or notes, never ones only predicted -- newest first: its times, peak,
Agenda lock, people, summary, notes and agenda counts. Sign-in only, as the
Plan page, whose sign-in it shows.

Passes are re-predicted from the TLE current at each (`passes_at`).
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["PLAN_LIST_PATH", "build_plan_list_page", "pass_rows"]

from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003 -- tyro needs this at runtime elsewhere
from typing import Any, Final
from urllib.parse import quote
from zoneinfo import ZoneInfo

from nicegui import run, ui

from cts1_mo_tools.time_str import age_str, duration_str

from . import overpasses, plan_ops
from .layout import add_live_times, page_shell
from .plan_auth import signed_in_user
from .plan_ops_page import build_login, passes_at

PLAN_LIST_PATH: Final = "/plan-list"

_LOCK_COLORS: Final = {
    "In Design": "grey",
    "Locked - Pending Review": "orange-8",
    "Locked - Ready to Send": "primary",
    "Locked - As Sent": "positive",
    "Locked - Planned, Not Sent": "negative",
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
            actions, distinct, uplink = plan_ops.agenda_tcmd_counts(
                commands, plan_ops.parse_stored_time(key)
            )
            error = ""
        except ValueError as exc:
            actions = distinct = uplink = None  # Shown "?", `error` on hover.
            error = f"The agenda has an error: {exc}"
        rows.append(
            {
                "key": key,
                "url": f"{plan_ops.PLAN_OPS_PATH}?aos={quote(key)}",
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
                "distinct": distinct,
                "uplink": uplink,
                "agenda_error": error,
            }
        )
    return rows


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
    _column("distinct", "Distinct TCMDs", sortable=True, align="right"),
    _column("uplink", "Uplink TCMDs", sortable=True, align="right"),
]


def _build_table(data_dir: Path) -> None:
    ui.add_css(_CSS)
    add_live_times()
    with ui.row().classes("w-full items-center gap-4"):
        ui.label("Plan List").classes("text-h5")
        ui.label(
            "Every RAO uplink pass in the plan (with rows or notes), newest "
            "first. Click a pass's AOS to open it on the Plan page."
        ).classes("text-gray-600")
        ui.space()
        search = (
            ui.input(placeholder="Search…").props("dense clearable").classes("w-64")
        )
        with search.add_slot("prepend"):
            ui.icon("search")
    table = ui.table(
        columns=_COLUMNS,
        rows=[],
        row_key="key",
        pagination={"rowsPerPage": 50, "sortBy": "aos", "descending": True},
    ).classes("w-full plan-list")
    table.props("dense wrap-cells :rows-per-page-options=[25,50,100,0] loading")
    search.bind_value(table, "filter")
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
    for f in ("actions", "distinct", "uplink"):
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
        rows = await run.io_bound(pass_rows, data_dir, datetime.now(UTC))
        table.rows = rows or []
        table.props(remove="loading")
        table.update()

    ui.timer(0, _load, once=True)
