"""The Plan page: the shared, password-gated plan of telecommands,
each assigned to an RAO uplink pass (or to "later"), editable by everyone
signed in at once -- every open page reloads when anyone changes it -- and
downloadable per pass as an agenda file. See `plan_ops` for the data layer.
"""

# pyright: standard
# NiceGUI doesn't support pyright strict very well.

from __future__ import annotations

__all__ = ["PLAN_OPS_PATH", "build_login", "build_plan_ops_page", "passes_at"]

import asyncio
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from zoneinfo import ZoneInfo

import orjson
import polars as pl
from nicegui import app, run, ui

from cts1_mo_tools import adcs_pointing as pointing
from cts1_mo_tools import blob_spec, cts1_tle_formatter
from cts1_mo_tools import cts1_plan_mpi_ops as mpi_ops
from cts1_mo_tools.cts1_spreadsheet_to_agenda import default_agenda_filename
from cts1_mo_tools.plural import plural
from cts1_mo_tools.telecommand_spec import FIRMWARE_TAG, TELECOMMANDS
from cts1_mo_tools.time_str import age_str, duration_str

from . import overpasses, plan_ops, plan_recipes, station_scores
from . import telecommand_builder as builder
from .layout import add_live_times, page_shell, search_by_words
from .overpasses_page import DEFAULT_MIN_ELEVATION_DEG
from .plan_auth import USER_KEY, signed_in_user
from .plan_ops import PLAN_OPS_PATH
from .plan_sheet import PlanSheet

if TYPE_CHECKING:
    from collections.abc import Callable

    import satkit as sk
    from nicegui.events import GenericEventArguments, UploadEventArguments


_PNG_JS: Final = (Path(__file__).parent / "plan_png.js").read_text()
_PNG_TIMEOUT_SEC: Final = 60
"""NiceGUI's default, 1 s, is too short for a big agenda's image."""
_TRAINING_KEY = "plan_ops_training"
_ALL = "all"
_LATER = "later"
_POLL_SEC = 2.0
_PASSES_BACK = timedelta(hours=12)
_PASSES_AHEAD = timedelta(days=3)
_SAME_PASS = timedelta(minutes=5)
"""How far a re-predicted pass's AOS may be from its stored key's."""
_SETTLED_AFTER = timedelta(days=2)
"""After this, no TLE from before a pass's AOS is still to come: its
re-prediction is final, and kept in `_settled_passes`."""
_settled_passes: dict[tuple[Path, str], overpasses.Overpass] = {}
"""`passes_at`'s final ones, by (data dir, key): it's ~3 ms a pass otherwise,
and the Plan List page asks for every pass in the plan."""
_BOXED: Final = 'outlined dense popup-content-class="font-mono"'
"""Props for the telecommand builder's fields: a box each, to see where one
ends (with `_MONO_CSS`'s class: values, and picklists, in monospace)."""
_MONO_CSS: Final = """
.tcmd-mono .q-field__native, .tcmd-mono .q-field__input {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
"""
_CONFIG_BADGES: Final = builder.config_badges()
# In '' quotes, to fit in an HTML attribute (no name or badge has a quote).
_BADGES_JS: Final = (
    orjson.dumps(builder.readiness_badges() | _CONFIG_BADGES).decode().replace('"', "'")
)
_TCMD_OPTION_SLOT: Final = (
    """
<q-item v-bind="props.itemProps">
  <q-item-section><q-item-label>{{ props.opt.label }}</q-item-label></q-item-section>
  <q-item-section side v-if="BADGES[props.opt.label]">
    <q-badge :label="BADGES[props.opt.label]"
      :color="BADGES[props.opt.label].startsWith('default: ') ? 'grey-7'
        : BADGES[props.opt.label] === 'high risk' ? 'negative' : 'orange-8'" />
  </q-item-section>
</q-item>
"""
).replace("BADGES", f"({_BADGES_JS})")
"""The telecommand and config variable picklists' options: a badge on any
telecommand not for operation, and with each variable's default."""
_PLAN_HORIZON = timedelta(days=1)  # Auto-populate's fallback From/To span.
# Passes come in groups ~12 h apart; a pass this far out starts the next group.
_NEXT_GROUP_GAP = timedelta(hours=6)


def build_plan_ops_page(
    data_dir: Path, users_file: Path, aos: str | None = None
) -> None:
    """`aos`: the uplink pass (its `plan_ops.pass_key`) to show first."""
    try:
        aos = aos and plan_ops.pass_key(plan_ops.parse_pass_url_time(aos))
    except ValueError:  # From the URL.
        aos = None
    add_live_times()
    ui.add_css(_MONO_CSS)
    # Tighter than other pages: on a laptop, the sheet needs the height.
    with page_shell().classes(remove="gap-4 p-4", add="gap-2 px-4 py-1"):
        user = signed_in_user(users_file)
        if user is None:
            build_login(users_file)
        else:
            _build_planner(data_dir, users_file, user, aos or None)


def build_login(users_file: Path) -> None:
    with ui.card().classes("mx-auto w-80"):
        ui.label("Plan sign-in").classes("text-lg font-bold")
        name = ui.input("Name").props("autocomplete=username").classes("w-full")
        password = (
            ui.input("Password", password=True)
            .props("autocomplete=current-password")
            .classes("w-full")
        )

        async def _submit() -> None:
            name_, password_ = name.value or "", password.value or ""
            if plan_ops.check_login(users_file, name_, password_):
                app.storage.user[USER_KEY] = name_
                ui.navigate.reload()
                return
            await asyncio.sleep(1)  # Slow down password guessing.
            ui.notify("Wrong name or password.", type="negative")

        password.on("keydown.enter", _submit)
        ui.button("Sign in", on_click=_submit).classes("w-full")
        if not plan_ops.load_users(users_file):
            ui.label("No users are configured on the server yet.").classes(
                "text-sm text-negative"
            )


_SHEET_COLUMNS: list[dict[str, Any]] = [
    {"name": "id", "type": "hidden"},
    {"name": "uplink", "title": "Uplink pass", "width": 130, "readOnly": True},
    {
        "name": "mode",
        "title": "Mode",
        "width": 110,
        "type": "dropdown",
        "source": ["Single", "Interval"],
    },
    {"name": "tsexec_start", "title": "tsexec Start (UTC)", "width": 180},
    {
        "name": "tsexec_end",
        "title": "tsexec End (UTC)",
        "width": 180,
        "modes": ["Interval"],
    },
    {"name": "interval", "title": "Interval", "width": 100, "modes": ["Interval"]},
    {"name": "telecommand", "title": "Telecommand", "width": 900, "minWidth": 520},
    {"name": "resp_fname", "title": "resp_fname", "width": 200},
    {"name": "repeat", "title": "Repeat", "width": 80, "modes": ["Single"]},
    {"name": "random", "title": "Random", "width": 80, "modes": ["Single"]},
    {"name": "notes", "title": "Notes", "width": 360},
    {"name": "updated", "title": "Last edit (UTC)", "width": 260, "readOnly": True},
    {"name": "check", "title": "Check", "width": 260, "readOnly": True},
    {"name": "locked", "type": "hidden"},  # "1": its pass's agenda is locked.
    {"name": "bad", "type": "hidden"},  # Fields shown red: "mode,interval".
]
"""The sheet's columns (Jspreadsheet column options), by command field. Each
`width` is the most the sheet sizes it to fit its contents, `minWidth` (default
50) the least; `modes` makes a column read-only and greyed on rows of any other
Mode (see `plan_sheet.js`), and blanks it when a row's Mode changes to one."""


def _sheet_columns(view: str | None) -> list[dict[str, Any]]:
    """`_SHEET_COLUMNS` for the view picked: for one pass, its Uplink pass
    column (the same on every row) last, out of the way."""
    if view in {_ALL, _LATER, None}:
        return _SHEET_COLUMNS
    return sorted(_SHEET_COLUMNS, key=lambda col: col["name"] == "uplink")


def _unused_fields(mode: str) -> set[str]:
    """The fields a command of Mode `mode` doesn't use (greyed in the sheet);
    none for a blank Mode."""
    mode = mode.strip().lower()
    return {
        col["name"]
        for col in _SHEET_COLUMNS
        if mode and "modes" in col and mode not in {m.lower() for m in col["modes"]}
    }


def _mode_fields(mode: str, row: dict[str, Any]) -> dict[str, str]:
    """The fields to set on `row` as its Mode becomes `mode`: blanks for the ones
    it doesn't use, and the defaults back for empty ones it now does (an empty
    Repeat sends a Single command 0 times)."""
    if not (mode := mode.strip().lower()):
        return {}  # The spare row: nothing's locked yet.
    out: dict[str, str] = {}
    for col in _SHEET_COLUMNS:
        if "modes" not in col:
            continue
        field = col["name"]
        if mode not in {m.lower() for m in col["modes"]}:
            out[field] = ""
        elif not str(row.get(field) or "").strip():
            out[field] = plan_ops.FIELD_DEFAULTS[field]
    return out


def _mode_updates(
    updates: list[tuple[int, str, str]], stored: dict[int, dict[str, Any]]
) -> list[tuple[int, str, str]]:
    """`_mode_fields`' changes for the stored commands whose Mode `updates` sets."""
    edited: dict[int, dict[str, Any]] = {}
    for i, field, value in updates:
        edited.setdefault(i, dict(stored.get(i, {})))[field] = value
    return [
        (i, field, value)
        for i, row in edited.items()
        if "mode" in {f for j, f, _ in updates if j == i}
        for field, value in _mode_fields(row["mode"], row).items()
    ]


def _pass_label(p: overpasses.Overpass) -> str:
    local = p.aos.astimezone(ZoneInfo(overpasses.RAO.timezone))
    return (
        f"{p.aos:%Y-%m-%d %H:%M}Z ({local:%a %H:%M} local), "
        f"max {p.max_elevation_deg:.0f}°"
    )


def _pass_key(p: overpasses.Overpass) -> str:
    return plan_ops.pass_key(p.aos)


_PICKED_INFO_CSS: Final = """
.pass-info { font-size: 0.875rem; line-height: 1.3; white-space: nowrap;
    margin-left: 0.4rem; }
.pass-info .k { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.05em;
    opacity: 0.55; margin-right: 0.35em; }
.pass-info .m { opacity: 0.6; }
.pass-stats { display: flex; gap: 0.4rem; padding: 0 0.3rem 0 0.5rem;
    border-left: 1px solid rgba(128, 128, 128, 0.35); white-space: nowrap; }
.pass-stats > div { display: flex; flex-direction: column; align-items: center;
    line-height: 1.15; }
.pass-stats b { font-size: 0.95rem; }
.pass-stats span { font-size: 0.68rem; opacity: 0.6; }
"""
"""The picked pass's info beside the picker (`_pass_info_html`) and its
agenda's counts (`_pass_stats_html`)."""


def _pass_info_html(key: str | None, p: overpasses.Overpass | None) -> str:
    """The picked pass `key` (`p`, if predicted): its times and peak, or the
    view picked instead."""
    if key in {_ALL, _LATER, None}:
        name = {_ALL: "All rows", _LATER: "Uplink later"}.get(key or "")
        return f"<b>{name}</b>" if name else '<span class="m">No pass picked</span>'
    if p is None:  # Not predicted.
        return (
            f'<span class="k">AOS</span>{key}Z <span class="m">(not predicted)</span>'
        )
    local = p.aos.astimezone(ZoneInfo(overpasses.RAO.timezone))
    return (
        f'<div><span class="k">AOS</span>{plan_ops.format_time(p.aos)}Z'
        f' <span class="m" title="Local time at RAO">{local:%a %H:%M}</span></div>'
        f'<div><span class="k">LOS</span>{p.los:%H:%M:%S}Z'
        f' <span class="m">· max {p.max_elevation_deg:.0f}° ·</span>'
        # Ticked in the browser (`layout.add_live_times`).
        f' AOS <span class="live-age coarse"'
        f' data-ms="{p.aos.timestamp() * 1000:.0f}">'
        f"{age_str(p.aos, coarse=True)}</span></div>"
    )


def _pass_stats_html(commands: list[dict[str, Any]], aos: str | None) -> str:
    """`commands`' rows, then (for a pass, `aos`) their agenda's distinct
    actions, exec TCMDs and uplink TCMDs: each a number over its name."""
    stats = [(str(len(commands)), "rows" if len(commands) != 1 else "row")]
    if aos is not None and commands:
        try:
            counts = plan_ops.agenda_tcmd_counts(
                commands, plan_ops.parse_stored_time(aos)
            )
            stats += [
                (f"{counts.actions:,}", "actions"),
                (f"{counts.exec:,}", "exec"),
                (f"{counts.uplink:,}", "uplink"),
            ]
        except ValueError:
            stats += [("?", "TCMDs")]  # The agenda has an error.
    return "".join(f"<div><b>{n}</b><span>{name}</span></div>" for n, name in stats)


def _commands_str(n: int) -> str:
    """Like " · 3 rows", appended to a pass's label; "" for none."""
    return f" · {plural(n, 'row')}" if n else ""


_FIT_TOOLS = """
const bar = getHtmlElement(%d);
const fit = () => {
  bar.classList.remove("icons-only");
  bar.classList.toggle("icons-only", bar.scrollWidth > bar.clientWidth);
};
const watch = new ResizeObserver(fit);
watch.observe(bar);
for (const child of bar.children) watch.observe(child);
"""
"""Show the toolbar's labels only while they fit on one row: re-checked as
the window, or anything on it (e.g. the pass's AOS/LOS), changes size."""


def _min_peak_tip(value: float | None) -> str:
    return f"Listing passes peaking above {value or 0:.0f}° (and passes with commands)"


_MAX_AGENDA_BYTES: Final = 5_000_000

_KEEP_SELECTION = "(e) => e.stopPropagation()"
"""For a `mousedown` outside the sheet: don't let it reach the document, where
Jspreadsheet would clear the sheet's selection (that the toolbar acts on)."""


def _build_planner(  # noqa: C901, PLR0915
    data_dir: Path, users_file: Path, user: str, link_aos: str | None
) -> None:
    live_db = data_dir / plan_ops.DB_FILENAME
    training_db = data_dir / plan_ops.TRAINING_DB_FILENAME
    trainee = plan_ops.training_only(users_file, user)
    training = trainee or bool(app.storage.user.get(_TRAINING_KEY))
    if training and not training_db.exists():
        plan_ops.reset_training_plan(live_db, training_db)
    store = plan_ops.PlanOpsStore(training_db if training else live_db)
    ui.add_head_html(f"<script>{_PNG_JS}</script>")
    passes: dict[str, overpasses.Overpass] = {}
    # Dialogs dim the plan lightly (Quasar's default 40% hides it), so it
    # stays readable behind Auto-populate.
    ui.add_css(".q-dialog__backdrop { background: rgba(0, 0, 0, 0.15); }")
    ui.add_css(_PICKED_INFO_CSS)
    ui.add_css(_SIDE_TABS_CSS)
    # Multi-line pass notes show one line (keeping the sheet's height) until
    # focused; `_mark_more` flags the hidden lines.
    ui.add_css(
        ".pass-note textarea { max-height: 1lh; overflow: hidden; }"
        # :focus-within, as Quasar doesn't mark a read-only (locked) field focused.
        " .pass-note:focus-within textarea { max-height: none; }"
        " .pass-note:focus-within .q-field__suffix { display: none; }"
        # Tools show icons only (each has a tooltip) when their labels don't
        # fit on one row (`_FIT_TOOLS` decides). In the first layer: Quasar's
        # `.block` is a layered !important, which beats any unlayered one.
        " @layer theme {"
        " .plan-tools.icons-only .q-btn .q-btn__content > .block"
        " { display: none !important; }"
        " .plan-tools.icons-only .q-btn .q-icon.on-left { margin-right: 0; } }"
        # Items keep their width (else labels wrap in place), so an overflow
        # shows `_FIT_TOOLS` that they don't fit.
        " .plan-tools > * { flex-shrink: 0; }"
        # Smaller labels, so they fit on smaller laptop screens before hiding.
        " .plan-tools .q-btn__content > .block, .plan-tools .q-toggle__label"
        " { font-size: 0.8rem; }"
        " .plan-tools.icons-only { flex-wrap: wrap; }"
        # A locked pass's Agenda lock: as the old banner, in place of it.
        " .agenda-locked .q-field__control { background: #546e7a;"
        " border-radius: 4px; padding: 0 6px; }"
        " .agenda-locked .q-field__native, .agenda-locked .q-field__label,"
        " .agenda-locked .q-icon { color: white; font-weight: bold; }"
    )
    seen_revision = -1

    def _who() -> str | None:
        """The user, if still allowed to edit."""
        if signed_in_user(users_file) is None:
            ui.notify("You've been signed out -- reload the page.", type="negative")
            return None
        return user

    if training:
        with ui.row().classes(
            "w-full items-center gap-3 no-wrap rounded px-3 py-1"
            " bg-amber-300 text-black"
        ):
            ui.icon("school")
            ui.label(
                "TRAINING -- a shared practice copy of the plan. Changes here "
                "don't affect the real plan; never uplink its agendas."
            ).classes("font-bold")
            ui.space()

            async def _reset() -> None:
                with ui.dialog() as dialog, ui.card():
                    ui.label(
                        "Replace the training plan with a copy of the real one, "
                        "for everyone in training mode? It can't be undone."
                    )
                    with ui.row():
                        ui.button("Cancel", on_click=dialog.close).props("flat")
                        ui.button(
                            "Reset", color="negative", on_click=lambda: dialog.submit(1)
                        )
                confirmed = await dialog == 1
                dialog.delete()
                if confirmed and _who() is not None:
                    plan_ops.reset_training_plan(live_db, training_db)
                    _reload()

            ui.button(
                "Reset from real plan", icon="restart_alt", on_click=_reset
            ).props("flat dense no-caps").classes("text-black")

    def _tool(text: str, icon: str, tip: str = "", **kwargs: Any) -> ui.button:
        button = ui.button(text, icon=icon, **kwargs).props("flat dense no-caps")
        if tip:
            # Named first: in icons-only mode the tooltip is all that says what it is.
            button.tooltip(f"{text.rstrip('…')}: {tip}")
        return button

    with (
        ui.row()
        .classes("plan-tools w-full items-center gap-1 no-wrap rounded px-1 py-1")
        # Grey (light and dark mode); amber in training.
        .style(
            "background: "
            + ("rgba(255, 193, 7, 0.25)" if training else "rgba(128, 128, 128, 0.12)")
        )
        .on("mousedown", js_handler=_KEEP_SELECTION)
    ) as toolbar:
        # The pass, first: the notes below and the sheet are of it.
        # Compact: an icon and its name; what's picked is told beside it.
        view = (
            ui.select({_ALL: "All rows"}, value=_ALL)
            .props(
                'dense borderless options-dense popup-content-style="min-width: 30rem"'
            )
            .classes("shrink-0")
            .tooltip("Pick the uplink pass")
        )
        with view.add_slot("selected"):
            ui.icon("satellite_alt", size="sm").classes("q-mr-xs")
            ui.label("Pass")

        def _min_peak_changed() -> None:
            min_peak_tip.set_text(_min_peak_tip(min_peak.value))
            _reload(force=True)

        # A filter seldom changed: an icon, its value in a menu.
        with ui.button(icon="filter_alt").props("flat dense color=grey-7"):
            min_peak_tip = ui.tooltip(_min_peak_tip(20))
            with ui.menu(), ui.card().classes("p-2"):
                min_peak = (
                    ui.number(
                        "Min peak elevation (°)",
                        value=20,
                        min=0,
                        max=90,
                        precision=0,
                        on_change=_min_peak_changed,
                    )
                    .props("dense autofocus")
                    .classes("w-44")
                )
        # What's picked: the pass's times and peak, then its agenda's counts.
        pass_window = ui.html("", sanitize=False).classes("pass-info shrink-0")
        # The tooltip sits outside the html, whose content replaces its children.
        with ui.element("div").classes("shrink-0"):
            agenda_counts = ui.html("", sanitize=False).classes("pass-stats")
            ui.tooltip(
                "Rows: Lines in spreadsheet\n"
                "Actions: Distinct telecommands, ignoring the tsexec/tssent\n"
                "Exec: How many telecommands will execute (distinct tssent values)\n"
                "Uplink: How many lines are made in the agenda, to be uplinked"
            ).classes("whitespace-pre-line text-sm")
        ui.separator().props("vertical")
        undo = _tool(
            "Undo",
            "undo",
            "Your last change -- if nobody else has changed the plan since (Ctrl+Z)",
        )
        ui.separator().props("vertical")
        insert_above = _tool("Above", "vertical_align_top", "Insert a row above")
        insert_below = _tool("Below", "vertical_align_bottom", "Insert a row below")
        delete = _tool("Delete", "delete", "Delete the selected rows", color="negative")
        ui.separator().props("vertical")
        sort_rows = _tool("Sort", "sort", "By uplink pass, then tsexec Start")
        # Seldom-used tools, out of the way: a tool's width, no dropdown arrow.
        # Not auto-close, so the Move/Copy items can open their submenus.
        with (
            _tool(
                "More",
                "more_horiz",
                "Move/copy rows, save a recipe, import or clear the agenda",
            ),
            ui.menu() as more_menu,
        ):

            def _submenu_item(text: str, tip: str) -> tuple[ui.menu_item, ui.menu]:
                """An item opening a submenu of passes (filled in by `_reload`)."""
                with ui.menu_item(auto_close=False).on(
                    "mousedown", js_handler=_KEEP_SELECTION
                ) as item:
                    ui.item_section(text)
                    with ui.item_section().props("side"):
                        ui.icon("keyboard_arrow_right")
                    submenu = ui.menu().props('anchor="top end" self="top start"')
                item.tooltip(tip)
                return item, submenu

            move_item, move_to = _submenu_item(
                "Move to", "Move the selected rows to another uplink pass"
            )
            _, copy_to = _submenu_item(
                "Copy to",
                "Copy the selected rows to an uplink pass (at the end, times"
                " unchanged)",
            )
            ui.separator()
            save_recipe = ui.menu_item("Save selected rows as a recipe…").on(
                "mousedown", js_handler=_KEEP_SELECTION
            )
            save_recipe.tooltip(
                "Timed from their pass's LOS, to add with Auto-populate"
            )
            ui.separator()
            import_agenda = ui.menu_item("Import agenda…")
            import_agenda.tooltip("Add the commands in an agenda .txt made elsewhere")
            clear_agenda = ui.menu_item("Clear agenda…").classes("text-negative")
            clear_agenda.tooltip("Delete all this pass's rows and its notes")
        ui.space()
        with (
            ui.dropdown_button("Export", icon="download", auto_close=True)
            .props("flat dense no-caps")
            .tooltip("Export: Download or copy the agenda")
        ):
            download, copy, copy_with_header, excel, png, copy_png = (
                ui.menu_item(text).on("mousedown", js_handler=_KEEP_SELECTION)
                for text in (
                    "Download agenda (.txt)",
                    "Copy table body",
                    "Copy table with header (pass info)",
                    "Download Excel",
                    "Download as image (.png)",
                    "Copy as image",
                )
            )
            ui.separator()
            excel_all = ui.menu_item(
                "Download Excel of all agendas (a sheet per pass)"
            ).on("mousedown", js_handler=_KEEP_SELECTION)
        build_tcmd = _tool(
            "Telecommand…",
            "construction",
            "Build a telecommand, a field per argument: edits the selected row's"
            " (if one's selected), else adds a row",
        )
        autopop = _tool(
            "Auto-populate…", "auto_fix_high", "Add rows from a recipe, windows, ..."
        )

        def _toggle_training(e: Any) -> None:
            app.storage.user[_TRAINING_KEY] = e.value
            ui.navigate.reload()

        ui.switch("Training", value=training, on_change=_toggle_training).props(
            "dense color=amber"
        ).tooltip(
            "You can only use training mode"
            if trainee
            else "Practice on a shared copy of the plan"
        ).set_enabled(not trainee)

        # Off on each page load: its warnings get in the way while drafting.
        validate = ui.switch(
            "Validate", value=False, on_change=lambda: _reload(force=True)
        )
        validate.props("dense").tooltip(
            "Show the Check column's warnings and invalid fields in red. Turn on"
            " when reviewing. Red itself when the rows shown have any."
        )

    note_inputs: dict[str, ui.input | ui.textarea | ui.select] = {}
    loaded_notes: dict[str, str] = {}  # As stored when last shown.
    notes_aos: str | None = None  # The pass they're of.

    def _set_note(field: str, value: str) -> None:
        note_inputs[field].value = value
        _mark_more(field)
        if (
            notes_aos is None
            or value == loaded_notes.get(field, "")
            or (who := _who()) is None
        ):
            return
        try:
            store.set_pass_note(notes_aos, field, value, who)
        except plan_ops.PlanLockedError as exc:
            ui.notify(str(exc), type="negative")
            return
        loaded_notes[field] = value

    async def _set_lock(value: str) -> None:
        """Set the Agenda lock -- confirming first, if the agenda was sent."""
        aos, old = notes_aos, loaded_notes.get("agenda_lock", "")
        if aos is None or value == old:
            return
        if old == plan_ops.AGENDA_SENT:
            p = passes.get(aos)
            when = age_str(p.aos if p else plan_ops.parse_stored_time(aos))
            with ui.dialog() as dialog, ui.card():
                ui.label(f"This agenda was sent: its pass's AOS is {when}.")
                ui.label(f'Unlock it as "{value}", for everyone?')
                with ui.row():
                    ui.button("Cancel", on_click=dialog.close).props("flat")
                    ui.button(
                        "Change it", color="warning", on_click=lambda: dialog.submit(1)
                    )
            confirmed = await dialog == 1
            dialog.delete()
            if not confirmed or notes_aos != aos:
                note_inputs["agenda_lock"].value = loaded_notes["agenda_lock"]
                return
        _set_note("agenda_lock", value)
        _reload(force=True)

    def _mark_more(field: str) -> None:
        """Flag a collapsed note's hidden lines, as "+2 more"."""
        note = note_inputs[field]
        if isinstance(note, ui.textarea):
            if hidden := (note.value or "").strip().count("\n"):
                note.props(f'suffix="+{hidden} more"')
            else:
                note.props(remove="suffix")

    with ui.row().classes("w-full items-start gap-2 no-wrap") as notes_panel:
        # The Agenda lock (the first field): a picklist, saved on pick; no
        # rules on who moves it where.
        lock = ui.select(
            list(plan_ops.AGENDA_LOCK_VALUES),
            label=plan_ops.PASS_NOTE_FIELDS["agenda_lock"],
            on_change=lambda e: _set_lock(e.value),
        ).props("dense options-dense")
        lock.classes("w-56")
        with lock.add_slot("prepend"):
            lock_icon = ui.icon("lock", size="xs")
        with lock:
            lock_tip = ui.tooltip()
        note_inputs["agenda_lock"] = lock
        for field, label in plan_ops.PASS_NOTE_FIELDS.items():
            if field == "agenda_lock":
                continue
            if field in {"summary", "notes"}:
                note = ui.textarea(label).props("dense autogrow rows=1")
                note.classes("pass-note")
            else:
                note = ui.input(label).props("dense")
            if field in {"summary", "notes"}:
                note.classes("flex-1")
            else:
                note.classes("w-44")
                with note.add_slot("append"):
                    ui.button(
                        "Me", on_click=lambda _, f=field: _set_note(f, user)
                    ).props("flat dense no-caps size=sm")
            # Saved on leaving the field, so others' edits don't fight typing.
            note.on("blur", lambda _, f=field: _set_note(f, note_inputs[f].value or ""))
            note_inputs[field] = note
    notes_panel.set_visibility(False)  # Until a pass is selected.
    sheet = PlanSheet(_SHEET_COLUMNS)
    shown: list[dict[str, Any]] = []  # The commands in the sheet, in order.

    def _options() -> dict[str, str]:
        """ "Uplink later", then the passes; each with its command count."""
        counts = Counter(c["uplink_aos"] for c in store.list_commands())
        locked = _locked_passes()
        # Low passes are hidden unless in use (by a command, selected or
        # linked to), so no command loses its pass.
        keep = {aos for aos in counts if aos} | {view.value, link_aos}
        options = {
            key: _pass_label(p)
            for key, p in passes.items()
            if p.max_elevation_deg >= (min_peak.value or 0) or key in keep
        }
        for aos in keep - options.keys() - {_ALL, _LATER, None}:
            options[aos] = f"{aos}Z"  # Passes too old (or re-predicted).
        labels = {_LATER: "Uplink later"} | dict(sorted(options.items()))
        now = datetime.now(UTC)
        return {
            key: ("🔒 " if key in locked else "")
            # Ended: kept listed (for its rows), but not to plan for.
            + ("past · " if key != _LATER and (_uplink_los(key) or now) < now else "")
            + label
            + _commands_str(counts[None if key == _LATER else key])
            for key, label in labels.items()
        }

    def _locked_passes() -> dict[str, str]:
        """The locked passes' Agenda locks, by `uplink_aos`."""
        return {
            aos: n["agenda_lock"]
            for aos, n in store.list_pass_notes().items()
            if plan_ops.is_locked(n["agenda_lock"])
        }

    def _uplink_los(aos: str | None) -> datetime | None:
        """The pass's predicted LOS -- or its AOS, if it's no longer predicted."""
        if aos is None:
            return None
        p = passes.get(aos)
        return p.los if p else plan_ops.parse_stored_time(aos)

    def _mark_validate() -> None:
        """Validate in red while `shown` has issues, even switched off (which
        only blanks them in the sheet), so they're noticed."""
        if any(c["check"] for c in shown):
            validate.props("color=negative keep-color").classes("text-negative")
        else:
            validate.props(remove="color keep-color").classes(remove="text-negative")
        if not validate.value:
            for c in shown:
                c["check"] = c["bad"] = ""

    def _reload(*, force: bool = False) -> None:
        nonlocal seen_revision
        revision = store.revision()
        if revision == seen_revision and not force:
            return
        seen_revision = revision
        options = _options()
        view.set_options({_ALL: "All rows"} | options)
        for menu, action in ((move_to, _move), (copy_to, _copy_to)):
            menu.clear()
            with menu:
                for key, label in options.items():
                    ui.menu_item(
                        label,
                        on_click=lambda _, key=key, action=action: (
                            more_menu.close() or action(key)  # Close returns None.
                        ),
                    ).on("mousedown", js_handler=_KEEP_SELECTION)
        locked = _locked_passes()
        commands = store.list_commands()
        made_at = plan_ops.file_made_times(commands)

        def _checks(c: dict[str, Any]) -> dict[str, str]:
            """Its Check warning and red fields."""
            los = _uplink_los(c["uplink_aos"])
            return {
                "check": plan_ops.check_command(c, los, made_at),
                "bad": ",".join(plan_ops.invalid_fields(c, los)),
            }

        shown[:] = [
            c
            | {
                "locked": "1" if c["uplink_aos"] in locked else "",
                "uplink": f"{c['uplink_aos'][5:16]}Z" if c["uplink_aos"] else "Later",
                "updated": f"{c['updated_by']} @ {c['updated_at']}Z",
            }
            | _checks(c)
            for c in commands
            if view.value == _ALL or (c["uplink_aos"] or _LATER) == view.value
        ]
        _mark_validate()
        view_lock = locked.get(view.value)
        sheet.props["locked"] = view_lock is not None  # Its spare row too.
        columns = _sheet_columns(view.value)
        sheet.props["columns"] = columns
        sheet.set_rows([[c[col["name"]] for col in columns] for c in shown])
        note_inputs["agenda_lock"].classes(
            add="agenda-locked" if view_lock else None,
            remove=None if view_lock else "agenda-locked",
        )
        lock_icon.set_visibility(view_lock is not None)
        lock_tip.set_text(
            "This agenda is read-only. Set its Agenda lock back to "
            f'"{plan_ops.AGENDA_LOCK_VALUES[0]}" to change it.'
            + (
                " Uplinker and Approved by can still be filled in."
                if plan_ops.note_editable("approved_by", view_lock or "")
                else ""
            )
            if view_lock
            else "Lock it when it's ready for review: locked, it's read-only."
        )
        for tool in (
            insert_above,
            insert_below,
            delete,
            move_item,
            autopop,
            build_tcmd,
            import_agenda,
        ):
            tool.set_enabled(view_lock is None)
        clear_agenda.set_enabled(view_lock is None and _selected_aos() is not None)
        for field, note in note_inputs.items():
            editable = plan_ops.note_editable(field, view_lock or "")
            if isinstance(note, ui.textarea):
                # Read-only, not disabled: it can still be focused to show every line.
                note.props(remove="readonly" if editable else None)
                note.props(None if editable else "readonly")
            else:
                note.set_enabled(editable)
        download.set_enabled(view.value not in {_ALL, _LATER})
        copy_with_header.set_enabled(view.value not in {_ALL, _LATER})
        png.set_enabled(view.value not in {_ALL, _LATER})
        copy_png.set_enabled(view.value not in {_ALL, _LATER})
        sort_due = view_lock is None and shown != sorted(shown, key=plan_ops.sort_key)
        sort_rows.set_enabled(sort_due)
        # Filled orange while due, so it's noticed; flat like the rest otherwise.
        if sort_due:
            sort_rows.props("unelevated color=orange-8", remove="flat")
        else:
            sort_rows.props("flat color=primary", remove="unelevated")
        undo.set_enabled(store.can_undo(user))
        pass_window.set_content(_pass_info_html(view.value, passes.get(view.value)))
        agenda_counts.set_content(_pass_stats_html(shown, _selected_aos()))
        _show_notes()

    def _show_notes() -> None:
        """The selected pass's notes -- leaving fields alone that haven't
        changed since shown, so typing isn't lost to someone else's edit."""
        nonlocal notes_aos
        aos, shown_aos = _selected_aos(), notes_aos
        notes_panel.set_visibility(aos is not None)
        stored = store.list_pass_notes().get(aos, {}) if aos else {}
        # Set before the values, so the picklist's on_change sees no edit.
        notes_aos = aos
        for field, note in note_inputs.items():
            value = stored.get(field, "")
            if field == "agenda_lock":
                value = value or plan_ops.AGENDA_LOCK_VALUES[0]
            changed = aos != shown_aos or value != loaded_notes.get(field, "")
            loaded_notes[field] = value
            if changed:
                note.value = value
                _mark_more(field)

    def _view_changed() -> None:
        _reload(force=True)
        # The picked pass's link in the address bar, to share; no new history.
        aos = _selected_aos()
        url = plan_ops.pass_url(aos) if aos else PLAN_OPS_PATH
        ui.run_javascript(
            f"history.replaceState(null, '', {orjson.dumps(url).decode()})"
        )

    view.on_value_change(_view_changed)

    def _selected_aos() -> str | None:
        return None if view.value in {_ALL, _LATER} else view.value

    def _on_cells_changed(e: GenericEventArguments) -> None:
        """A typed, pasted or filled edit -- new rows (no id) become commands."""
        if (who := _who()) is None:
            return
        uplinks = {c["id"]: c["uplink_aos"] for c in shown}

        def _value(c: dict[str, Any]) -> str:
            """Its value -- a tsexec like "LOS + 1m" as the time it means."""
            if c["field"] not in {"tsexec_start", "tsexec_end"}:
                return c["value"]
            aos = _selected_aos() if c["id"] is None else uplinks.get(int(c["id"]))
            p = passes.get(aos) if aos else None
            return plan_ops.resolve_pass_time(c["value"], p and p.aos, p and p.los)

        new_rows: dict[int, dict[str, Any]] = {}
        updates: list[tuple[int, str, str]] = []
        try:
            for c in e.args:
                if c["id"] is None:
                    new_rows.setdefault(c["row"], {})[c["field"]] = _value(c)
                else:
                    updates.append((int(c["id"]), c["field"], _value(c)))
            # A Mode change blanks what it leaves unused -- last, so it wins
            # over the rest of a paste.
            for r in new_rows.values():
                r.update(_mode_fields(r.get("mode", ""), r))
            updates += _mode_updates(updates, {c["id"]: c for c in shown})
            if updates:
                store.update_fields(updates, who)
            if new_rows:
                store.add(
                    [
                        # Unpasted columns get defaults; read-only ones are ignored.
                        {k: v for k, v in r.items() if k in plan_ops.EDITABLE_FIELDS}
                        | {"uplink_aos": _selected_aos()}
                        for _, r in sorted(new_rows.items())
                    ],
                    who,
                )
        except ValueError as exc:
            ui.notify(str(exc), type="negative")
        _reload(force=True)  # Also undoes edits to read-only columns.

    sheet.on("cells_changed", _on_cells_changed)

    def _try(write: Callable[[], object]) -> None:
        """Do `write`, then reload -- or say why a locked agenda refused it."""
        try:
            write()
        except plan_ops.PlanLockedError as exc:
            ui.notify(str(exc), type="negative", multi_line=True)
        _reload()

    async def _selected_ids() -> list[int]:
        ids = await sheet.selected_ids()
        if not ids:
            ui.notify("Select a cell in each row first.")
        return ids

    def _recipe_row(c: dict[str, Any]) -> dict[str, str]:
        """Command `c` as a recipe row: its times as "LOS + ..." of its pass."""
        row = {f: c[f] for f in plan_ops.EDITABLE_FIELDS}
        for field in ("tsexec_start", "tsexec_end"):
            text = row[field].strip()
            if text in {"", "0", "past"}:
                continue
            p = passes.get(c["uplink_aos"]) if c["uplink_aos"] else None
            if p is None:
                msg = (
                    f"{c['telecommand'] or 'A row'}: its uplink pass has no "
                    "predicted LOS to time it from."
                )
                raise ValueError(msg)
            row[field] = plan_recipes.format_los_offset(
                plan_ops.parse_stored_time(text), p.los
            )
        return row

    async def _save_recipe() -> None:
        if not (ids := await _selected_ids()) or (who := _who()) is None:
            return
        chosen = set(ids)
        try:
            rows = [_recipe_row(c) for c in shown if c["id"] in chosen]
        except ValueError as exc:
            ui.notify(f"Can't save it: {exc}", type="negative", multi_line=True)
            return
        saved = {r["name"]: r for r in store.list_recipes()}
        builtin = {r["name"] for r in plan_recipes.BUILTIN_RECIPES}
        with ui.dialog() as dialog, ui.card().classes("w-[32rem] max-w-full"):
            ui.label(f"Save {plural(len(rows), 'row')} as a recipe").classes(
                "font-bold"
            )
            name = ui.input("Name").classes("w-full")
            notes = ui.input("Notes (optional)").classes("w-full")
            warning = ui.label().classes("text-sm text-orange-700")

            def _check_name() -> None:
                n = (name.value or "").strip()
                warning.text = (
                    "That's a built-in recipe's name -- pick another."
                    if n in builtin
                    else f"Replaces the one {saved[n]['updated_by']} saved."
                    if n in saved
                    else ""
                )

            name.on_value_change(_check_name)
            with ui.row():
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Save", on_click=lambda: dialog.submit(1))
        confirmed = await dialog == 1
        recipe_name, recipe_notes = (name.value or "").strip(), notes.value or ""
        dialog.delete()
        if not confirmed:
            return
        if not recipe_name or recipe_name in builtin:
            ui.notify("Give it a name that isn't a built-in one's.", type="negative")
            return
        store.save_recipe(recipe_name, recipe_notes, rows, who)
        ui.notify(f"Saved the recipe {recipe_name!r}.", type="positive")

    save_recipe.on_click(_save_recipe)

    async def _copy_to(to: str) -> None:
        if (ids := await _selected_ids()) and (who := _who()) is not None:
            chosen = set(ids)
            rows = [
                {f: c[f] for f in plan_ops.EDITABLE_FIELDS}
                | {"uplink_aos": None if to == _LATER else to}
                for c in shown
                if c["id"] in chosen
            ]
            _try(lambda: store.add(rows, who))

    async def _move(to: str) -> None:
        if (ids := await _selected_ids()) and (who := _who()) is not None:
            _try(lambda: store.move(ids, None if to == _LATER else to, who))

    async def _insert(*, above: bool) -> None:
        """A blank command just above or below the selection, at the selected
        row's tsexec Start (so the rows stay sorted, if they were).
        """
        if not (ids := await _selected_ids()) or (who := _who()) is None:
            return
        target = ids[0 if above else -1]
        y = next((i for i, c in enumerate(shown) if c["id"] == target), None)
        if y is None:  # Deleted by someone else meanwhile.
            return
        row = shown[y]
        y2 = y - 1 if above else y + 1
        # Halfway to the neighbouring row (or 1 past the last).
        # shortcut: float halving runs out after ~50 inserts in one gap (rows
        # then tie, ordered by id); Sort rows renumbers them.
        position = (
            (row["position"] + shown[y2]["position"]) / 2
            if 0 <= y2 < len(shown)
            else row["position"] + (-1 if above else 1)
        )
        new_row = {
            "position": position,
            "uplink_aos": row["uplink_aos"],
            "tsexec_start": row["tsexec_start"],
            "telecommand": "",
        }
        _try(lambda: store.add([new_row], who))

    def _sort() -> None:
        if (who := _who()) is not None:
            _try(lambda: store.sort([c["id"] for c in shown], who))

    sort_rows.on_click(_sort)

    def _undo() -> None:
        def undo_it() -> None:
            if (who := _who()) is not None and (why := store.undo(who)):
                ui.notify(why, type="warning")

        _try(undo_it)

    undo.on_click(_undo)
    sheet.on("undo", _undo)  # Ctrl+Z
    insert_above.on_click(lambda: _insert(above=True))
    insert_below.on_click(lambda: _insert(above=False))

    async def _delete() -> None:
        if not (ids := await _selected_ids()) or (who := _who()) is None:
            return
        with ui.dialog() as dialog, ui.card():
            ui.label(f"Delete {plural(len(ids), 'row')} for everyone?")
            with ui.row():
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button(
                    "Delete", color="negative", on_click=lambda: dialog.submit("yes")
                )
        confirmed = await dialog == "yes"
        dialog.delete()
        if confirmed:
            _try(lambda: store.delete(ids, who))

    delete.on_click(_delete)

    def _import_agenda() -> None:
        aos = _selected_aos()  # As the dialog says, whatever's picked later.

        async def _add(e: UploadEventArguments) -> None:
            try:
                rows = plan_ops.parse_agenda((await e.file.read()).decode("utf-8-sig"))
            except ValueError as exc:
                upload.reset()
                ui.notify(
                    f"Nothing imported from {e.file.name}.\n{exc}",
                    type="negative",
                    multi_line=True,
                    classes="whitespace-pre-line",
                )
                return
            dialog.close()
            if not rows:
                ui.notify(f"No commands in {e.file.name}.", type="warning")
            elif (who := _who()) is not None:

                def _write() -> None:
                    store.add([r | {"uplink_aos": aos} for r in rows], who)
                    if aos:  # "Uplink later" has no notes.
                        old = store.list_pass_notes().get(aos, {}).get("notes", "")
                        note = (
                            f"Imported {plural(len(rows), 'row')} from {e.file.name}"
                            f" ({who}, {datetime.now(UTC):%Y-%m-%d %H:%M}Z). Its"
                            " @tssent values were discarded."
                        )
                        store.set_pass_note(
                            aos, "notes", f"{old.rstrip()}\n{note}".lstrip(), who
                        )
                    ui.notify(f"Imported {plural(len(rows), 'row')}.", type="positive")

                _try(_write)

        with ui.dialog() as dialog, ui.card().classes("max-w-lg"):
            to = f"the {aos[:16]}Z agenda" if aos else '"Uplink later"'
            ui.label(f"Import an agenda into {to}").classes("text-lg font-bold")
            ui.label(
                "Adds a row per command, after any already there. Its @tssent"
                " values and comments aren't kept: exporting makes new @tssents."
            )
            upload = ui.upload(
                label="Pick or drop an agenda .txt",
                auto_upload=True,
                max_file_size=_MAX_AGENDA_BYTES,
                on_upload=_add,
                on_rejected=lambda: ui.notify(
                    "Pick one .txt file, up to 5 MB.", type="negative"
                ),
            )
            upload.props("accept=.txt").classes("w-full")
            ui.button("Cancel", on_click=dialog.close).props("flat")
        dialog.on("hide", dialog.delete)
        dialog.open()

    import_agenda.on_click(_import_agenda)

    async def _clear_agenda() -> None:
        if (aos := _selected_aos()) is None or (who := _who()) is None:
            return
        p = passes.get(aos)
        start = p.aos if p else plan_ops.parse_stored_time(aos)
        n_rows = sum(c["uplink_aos"] == aos for c in store.list_commands())
        past = start < datetime.now(UTC)
        with ui.dialog() as dialog, ui.card().classes("max-w-lg"):
            ui.label(f"Clear the {aos[:16]}Z agenda for everyone?").classes(
                "text-lg font-bold"
            )
            ui.label(
                f"Deletes its {plural(n_rows, 'row')} and all its notes ("
                + ", ".join(plan_ops.PASS_NOTE_FIELDS.values())
                + ")."
            )
            understood = None
            if past:
                with ui.row().classes(
                    "w-full items-start no-wrap gap-2 rounded p-3 bg-red-1"
                    " text-negative"
                ):
                    ui.icon("warning", size="md")
                    ui.label(
                        f"This pass is in the past (AOS {age_str(start)}). Its "
                        "agenda and notes are the record of what was planned and "
                        "sent for it: clear them only if that record is wrong."
                    ).classes("font-bold")
                understood = ui.checkbox("I understand this deletes a past record")
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                confirm = ui.button(
                    "Clear past agenda" if past else "Clear agenda",
                    color="negative",
                    on_click=lambda: dialog.submit("yes"),
                )
                if understood is not None:
                    confirm.bind_enabled_from(understood, "value")
        confirmed = await dialog == "yes"
        dialog.delete()
        if confirmed:
            _try(lambda: store.clear_pass(aos, who))

    clear_agenda.on_click(_clear_agenda)

    def _download() -> None:
        aos = view.value
        commands = [c for c in store.list_commands() if c["uplink_aos"] == aos]
        start = plan_ops.parse_stored_time(aos)
        try:
            text = plan_ops.build_pass_agenda(commands, start)
        except ValueError as exc:
            ui.notify(str(exc), type="negative", multi_line=True)
            return
        text = plan_ops.pass_notes_comment(*_pass_info_args(aos)) + text
        if training:
            text = "# TRAINING PLAN -- NOT FOR UPLINK\n\n" + text
        name = default_agenda_filename(start)
        ui.download.content(text, f"TRAINING_{name}" if training else name)

    download.on_click(_download)

    def _pass_info_args(
        aos: str,
    ) -> tuple[dict[str, str], datetime, datetime | None, float | None]:
        """The uplink pass `aos`'s notes, AOS, LOS and max elevation."""
        p = passes.get(aos)
        return (
            store.list_pass_notes().get(aos, {}),
            p.aos if p else plan_ops.parse_stored_time(aos),
            p and p.los,
            p and p.max_elevation_deg,
        )

    def _info() -> list[list[str]]:
        """The viewed uplink pass's info rows ([] for all, or later)."""
        if view.value in {_ALL, _LATER}:
            return []
        return plan_ops.pass_info_rows(*_pass_info_args(view.value))

    def _table() -> list[list[str]]:
        return plan_ops.table_rows(shown)

    def _copy(*, header: bool) -> None:
        rows = plan_ops.with_info(_table(), _info()) if header else _table()
        ui.clipboard.write(plan_ops.to_tsv(rows))
        ui.notify("Copied -- paste into Excel or Google Sheets.")

    copy.on_click(lambda: _copy(header=False))
    copy_with_header.on_click(lambda: _copy(header=True))

    def _excel() -> None:
        name = "all" if view.value == _ALL else view.value.replace(":", "")
        ui.download.content(
            plan_ops.to_xlsx(_table(), _info()),
            f"{'TRAINING_' if training else ''}plan_ops_{name.replace(' ', '_')}.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    excel.on_click(_excel)

    async def _png(filename: str) -> None:
        """Drawn by `plan_png.js`; copied to the clipboard if no `filename`."""
        title = "TRAINING PLAN -- NOT FOR UPLINK" if training else ""
        table = _table()
        unused = [[False] * len(table[0])] + [
            [k in _unused_fields(c["mode"] or "") for k in plan_ops.TABLE_COLUMNS]
            for c in shown
        ]
        # As the sheet shows them (none with Validate off): fields that won't
        # build an agenda, and each row's Check warning (as a last column).
        bad = [[False] * len(table[0])] + [
            [k in c["bad"].split(",") for k in plan_ops.TABLE_COLUMNS] for c in shown
        ]
        if any(c["check"] for c in shown):
            table = [[*table[0], "Check"]] + [
                [*row, c["check"]] for row, c in zip(table[1:], shown, strict=True)
            ]
            unused = [[*row, False] for row in unused]
            bad = [[*row, False] for row in bad]
        if len({row[0] for row in table[1:]}) <= 1:  # Its "Uplink pass" column.
            table = [row[1:] for row in table]
            unused = [row[1:] for row in unused]
            bad = [row[1:] for row in bad]
        flagged = [False] + [bool(c["check"]) for c in shown]
        aos = _selected_aos()
        counts = plan_ops.agenda_counts_str(
            shown, plan_ops.parse_stored_time(aos) if aos else None
        )
        args = orjson.dumps(
            [table, unused, _info(), title, filename, bad, flagged, counts]
        ).decode()
        working = ui.notification("Making the image…", spinner=True, timeout=None)
        try:
            error = await ui.run_javascript(
                f"return await planPng(...{args});", timeout=_PNG_TIMEOUT_SEC
            )
        except TimeoutError:
            error = f"no answer from the browser in {_PNG_TIMEOUT_SEC} s"
        finally:
            working.dismiss()
        if error:
            ui.notify(f"Couldn't make the image ({error}).", type="negative")
        elif not filename:
            ui.notify("Image copied.")

    png.on_click(
        lambda: _png(
            f"{'TRAINING_' if training else ''}plan_ops_"
            f"{view.value.replace(':', '').replace(' ', '_')}.png"
        )
    )
    copy_png.on_click(lambda: _png(""))

    def _excel_all() -> None:
        by_aos: dict[str | None, list[dict[str, Any]]] = {}
        for c in store.list_commands():  # In the sheet's row order.
            uplink = f"{c['uplink_aos'][5:16]}Z" if c["uplink_aos"] else "Later"
            by_aos.setdefault(c["uplink_aos"], []).append(c | {"uplink": uplink})
        if not by_aos:
            ui.notify("No commands to export.", type="warning")
            return
        sheets = {
            # Sheet titles can't hold ":" (and max 31 chars).
            (aos[:16].replace(":", "") + "Z" if aos else "Later"): (
                plan_ops.table_rows(commands),
                plan_ops.pass_info_rows(*_pass_info_args(aos)) if aos else [],
            )
            for aos, commands in sorted(by_aos.items(), key=lambda i: i[0] or "")
        }
        ui.download.content(
            plan_ops.to_xlsx_sheets(sheets),
            f"{'TRAINING_' if training else ''}plan_ops_all_agendas.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    excel_all.on_click(_excel_all)

    autopop.on_click(
        lambda: _open_autopopulate(data_dir, store, _who, _selected_aos(), passes)
    )

    async def _build_telecommand() -> None:
        """Edit the selected row's telecommand, or add one if none's selected."""
        ids = await sheet.selected_ids()
        if len(ids) > 1:
            ui.notify("Select one row to edit (or none, to add one).")
            return
        editing = next((c for c in shown if ids and c["id"] == ids[0]), None)
        _open_telecommand_builder(
            store,
            _who,
            _selected_aos(),
            passes,
            editing,
            lambda: _reload(force=True),
        )

    build_tcmd.on_click(_build_telecommand)

    async def _load_passes() -> None:
        now = datetime.now(UTC)
        try:
            tle = overpasses.load_latest_tle(data_dir, overpasses.DEFAULT_NORAD_ID)
            found = await run.io_bound(
                overpasses.compute_overpasses,
                tle,
                overpasses.RAO,
                now - _PASSES_BACK,
                now + _PASSES_AHEAD,
            )
        except LookupError as exc:
            ui.notify(f"No pass predictions: {exc}", type="warning")
            found = []
        passes.update({_pass_key(p): p for p in found or []})
        # Passes with rows outside that window, labelled the same way.
        old: set[str] = {c["uplink_aos"] or "" for c in store.list_commands()}
        old |= {link_aos or ""}
        old -= passes.keys() | {""}
        passes.update(await run.io_bound(passes_at, data_dir, old) or {})
        # Pick the pass before the first load, so "All rows" doesn't flash
        # first. Default to the next pass the picker lists: one it doesn't
        # (below Min peak) would select nothing, its value None.
        view.set_options({_ALL: "All rows"} | _options())
        upcoming = [
            key
            for key in sorted(view.options)
            if (p := passes.get(key)) is not None and p.aos > now
        ]
        pick = link_aos or (upcoming[0] if upcoming and view.value == _ALL else None)
        if pick and pick != view.value:
            view.value = pick  # Reloads the sheet.
        else:
            _reload(force=True)
        poll.activate()

    ui.timer(0, _load_passes, once=True)
    # Not until the pass is picked: else it would show "All rows" meanwhile.
    poll = ui.timer(_POLL_SEC, _reload, active=False)
    ui.timer(0, lambda: ui.run_javascript(_FIT_TOOLS % toolbar.id), once=True)


def passes_at(data_dir: Path, keys: set[str]) -> dict[str, overpasses.Overpass]:
    """The uplink passes `keys` (stored `uplink_aos`), each re-predicted from the
    TLE current at its AOS (as it was planned with); none for one not found."""
    out: dict[str, overpasses.Overpass] = {}
    settled_before = datetime.now(UTC) - _SETTLED_AFTER
    for key in keys:
        if p := _settled_passes.get((data_dir, key)):
            out[key] = p
            continue
        aos = plan_ops.parse_stored_time(key)
        try:
            tle = overpasses.load_latest_tle(
                data_dir, overpasses.DEFAULT_NORAD_ID, before=aos
            )
        except LookupError:
            continue
        found = overpasses.compute_overpasses(
            tle, overpasses.RAO, aos, aos + timedelta(minutes=1)
        )
        # The key is its AOS to the minute down; allow for TLE differences.
        if near := [p for p in found if abs(p.aos - aos) < _SAME_PASS]:
            out[key] = min(near, key=lambda p: abs(p.aos - aos))
            if aos < settled_before:
                _settled_passes[(data_dir, key)] = out[key]
    return out


def _plan_window(
    uplink_aos: str | None, passes: dict[str, overpasses.Overpass]
) -> tuple[datetime, datetime]:
    """Auto-populate's default From/To: from the uplink pass's LOS (or now, for
    "later") to the AOS of the first uplink pass over 6 h on -- the start of the
    next pass group. 24 h on if there's no such pass.
    """
    if uplink_aos is None:
        start = end_from = datetime.now(UTC)
    else:
        end_from = plan_ops.parse_stored_time(uplink_aos)
        p = passes.get(uplink_aos)
        # From shows whole minutes: up, so it's after the pass, not in it.
        start = _ceil_minute(p.los) if p else end_from
    end = _uplink_pass_aos(passes, end_from + _NEXT_GROUP_GAP, forward=True)
    return start, end or end_from + _PLAN_HORIZON


def _ceil_minute(t: datetime) -> datetime:
    return (t + timedelta(minutes=1) - timedelta(microseconds=1)).replace(
        second=0, microsecond=0
    )


def _span(d: timedelta) -> str:
    """Like "1 h 05 min" or "12 min"."""
    minutes = round(abs(d).total_seconds() / 60)
    if not minutes:
        return "under 1 min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"


def _uplink_passes(passes: dict[str, overpasses.Overpass]) -> list[overpasses.Overpass]:
    """The passes high enough to uplink on, in time order."""
    return sorted(
        (
            p
            for p in passes.values()
            if p.max_elevation_deg >= DEFAULT_MIN_ELEVATION_DEG
        ),
        key=lambda p: p.aos,
    )


def _near_pass(t: datetime, passes: dict[str, overpasses.Overpass]) -> str:
    """Where `t` is relative to the nearest uplink pass."""
    if not (candidates := _uplink_passes(passes)):
        return "no uplink passes predicted"

    def distance(p: overpasses.Overpass) -> timedelta:
        return max(p.aos - t, t - p.los, timedelta(0))

    p = min(candidates, key=distance)
    local = p.aos.astimezone(ZoneInfo(overpasses.RAO.timezone))
    name = (
        f"the {p.aos:%H:%M}-{p.los:%H:%M}Z ({local:%a %H:%M} local) uplink pass "
        f"(max {p.max_elevation_deg:.0f}°)"
    )
    if p.aos <= t <= p.los:
        return f"During {name}"
    if t < p.aos:
        return f"{_span(p.aos - t)} before {name} starts"
    return f"{_span(t - p.los)} after {name} ends"


def _uplink_pass_aos(
    passes: dict[str, overpasses.Overpass], t: datetime, *, forward: bool
) -> datetime | None:
    """The next (or previous) uplink pass's AOS from `t`, to the minute down --
    so a range to it ends before the pass; None if there's none."""
    aoses = [p.aos.replace(second=0, microsecond=0) for p in _uplink_passes(passes)]
    if forward:  # Past one `t` was itself rounded down to.
        return next((a for a in aoses if a > t + timedelta(minutes=1)), None)
    return next((a for a in reversed(aoses) if a < t), None)


def _uplink_pass_los(
    passes: dict[str, overpasses.Overpass], t: datetime, *, forward: bool
) -> datetime | None:
    """The next (or previous) uplink pass's LOS from `t`, to the minute up --
    so a range from it starts after the pass; None if there's none."""
    loses = [_ceil_minute(p.los) for p in _uplink_passes(passes)]
    if forward:
        return next((x for x in loses if x > t), None)
    return next((x for x in reversed(loses) if x < t), None)


_MAX_RANGE = timedelta(days=7)
"""Longest auto-populate time range -- the photo search samples every second."""


def _time_range(start_text: str, end_text: str) -> tuple[datetime, datetime]:
    """The auto-populate dialog's From/To, as UTC datetimes.

    Raises:
        ValueError: If either isn't a date and time, or they're out of order
            or over `_MAX_RANGE` apart.
    """
    start, end = (datetime.fromisoformat(t.strip()) for t in (start_text, end_text))
    # Naive means UTC; a typed offset is converted.
    start, end = (
        (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC) for t in (start, end)
    )
    if not start < end <= start + _MAX_RANGE:
        msg = f"'To' must be after 'From', by at most {_MAX_RANGE.days} days."
        raise ValueError(msg)
    return start, end


def _capture_blob_select() -> ui.select:
    """Which camera capture blob photos use: the newest, unless picked."""
    return ui.select(
        plan_ops.CAMERA_CAPTURE_BLOBS,
        value=next(iter(plan_ops.CAMERA_CAPTURE_BLOBS)),
        label="Capture blob",
    ).tooltip(
        "v3 leaves the camera on while more captures are pending (and sets it up "
        "itself if it's off), so a pass needs one camera_setup. v2 turns it off "
        "after each capture."
    )


def _camera_setup_checkbox(blob: ui.select) -> ui.checkbox:
    """Whether v3 photo passes get a camera_setup (v2 always does): off by
    default, as v3 sets the camera up itself."""
    return (
        ui.checkbox("Include camera_setup() commands")
        .bind_visibility_from(blob, "value", lambda v: v != "camera_capture_v2")
        .tooltip("Before each pass's first capture, at Setup to capture.")
    )


def _overhead_number() -> ui.number:
    """Each downlink's time on top of sending its bytes."""
    return ui.number(
        "Pause between repeats (s)",
        value=plan_ops.DOWNLINK_OVERHEAD_SEC,
        min=0,
        precision=0,
    ).tooltip(
        "Added to each downlink's bytes / "
        f"{plan_ops.DOWNLINK_BYTES_PER_SEC} B/s (running the command, its "
        "response): the interval it's repeated at."
    )


_SIDE_TABS_CSS: Final = (
    ".side-tabs .q-tab { justify-content: flex-start; text-align: left; }"
    " .side-tabs .q-tab__label { white-space: normal; }"
    " .side-tabs .q-tab--active .q-tab__label { font-weight: 600; }"
    " .side-tabs .q-tab__indicator { width: 3px; }"
)
"""Auto-populate's tabs, down its side: left-aligned, long labels wrapped."""


def _light_text(d: dict[str, Any]) -> tuple[str, str]:
    """(icon, text) of the light at a calibration spot, from its details."""
    sun = d["sun_at_place_deg"]
    if sun >= 0:
        return "wb_sunny", f"Sun {sun:.0f}° up"
    _, lit = d["moon"]
    if d["moon_at_place_deg"] > 0:
        return "dark_mode", f"Moon {d['moon_at_place_deg']:.0f}° up, {lit:.0%} lit"
    return "nights_stay", "dark, Moon down"


def _show_calibration_spots(
    where: ui.column,
    problems: list[str],
    details: list[dict[str, Any]],
    *,
    coast: bool,
) -> None:
    """A line per planned pass (or why not) of the Calibration photos tab."""
    where.clear()
    with where:
        if problems:
            _section_label("Planned spots" if coast else "Planned places")
        for problem, d in zip(problems, details, strict=True):
            with ui.row().classes("items-center gap-2 text-sm no-wrap"):
                if problem:
                    ui.icon("warning", size="xs").classes("text-orange-600")
                    ui.label(problem).classes("text-orange-800")
                    continue
                ui.icon("place", size="xs").classes("text-primary")
                ui.label(f"{d['lat']:.2f}, {d['lon']:.2f}").classes(
                    "font-mono w-32 whitespace-nowrap"
                )
                ui.label(f"{plan_ops.format_time(d['at'])} UTC").classes(
                    "font-mono w-56 whitespace-nowrap"
                )
                icon, light = _light_text(d)
                ui.icon(icon, size="xs").classes("text-gray-500")
                ui.label(light).classes("w-44 whitespace-nowrap")
                if not coast:
                    off = d["off_boresight_deg"]
                    # The picture's ~20° from its centre to top and bottom.
                    ui.label(f"{off:.0f}° off centre").classes(
                        "text-orange-700" if off > 15 else "text-gray-600"  # noqa: PLR2004
                    )


_TOGGLE_PROPS: Final = (
    "no-caps unelevated dense rounded padding='2px 12px' color=grey-2 "
    "text-color=grey-9 toggle-color=primary toggle-text-color=white"
)
"""A segmented choice: unpicked options shaded, so they read as buttons."""


def _tab_group(text: str) -> None:
    """A heading over the side tabs after it, in Auto-populate."""
    ui.label(text).classes(
        "px-2 pt-4 pb-1 text-xs font-semibold uppercase tracking-wider text-gray-500"
    )


def _section_label(text: str) -> None:
    """A small heading over a group of a tab's fields."""
    ui.label(text).classes(
        "text-xs font-semibold uppercase tracking-wider text-gray-500"
    )


def _shift_selects_range(table: ui.table) -> None:
    """Shift-clicking a row's checkbox sets every row from the last one clicked
    to it, in the order shown (which only the browser knows), the same way."""
    table.on(
        "selection",
        js_handler=f"""({{keys, added, evt}}) => {{
            if (!evt) return;  // The header's checkbox, or our own below.
            const t = getElement({table.id}).$refs.qRef;
            const last = t.$el.dataset.lastClicked;
            t.$el.dataset.lastClicked = keys[0];
            if (!evt.shiftKey) return;
            const shown = t.filteredSortedRows;
            const key = (row) => row[t.rowKey];
            const ends = [last, keys[0]].map((k) =>
                shown.findIndex((row) => key(row) === k));
            if (ends.includes(-1)) return;  // Filtered out since, or no last.
            const ticked = new Set(t.selected.map(key));
            const rows = shown
                .slice(Math.min(...ends), Math.max(...ends) + 1)
                .filter((r) => key(r) !== keys[0] && ticked.has(key(r)) !== added);
            if (rows.length)
                t.$emit("selection", {{rows, keys: rows.map(key), added}});
        }}""",
    )
    # Else the browser selects the text in between too.
    table.on("mousedown", js_handler="(e) => e.shiftKey && e.preventDefault()")


def _is_coast(where: str | None) -> bool:
    """Whether the Calibration photos tab picks coastline spots."""
    return where == "coast"


_PHOTO_FOLDERS: Final = {
    "month": "camera/yyyy-mm/",
    "day": "camera/yyyy-mm-dd/",
}
_PLACES_COLUMNS: Final = [
    {"name": "n", "label": "#", "field": "n", "align": "right"},
    {"name": "lat", "label": "Latitude (°)", "field": "lat", "align": "right"},
    {"name": "lon", "label": "Longitude (°)", "field": "lon", "align": "right"},
    {"name": "height", "label": "Height (m)", "field": "height", "align": "right"},
    {
        "name": "look",
        "label": "Forward off-nadir (°)",
        "field": "look",
        "align": "right",
    },
    {
        "name": "off_nadir",
        "label": "Est. off-nadir (°)",
        "field": "off_nadir",
        "align": "right",
    },
    {"name": "at", "label": "Photo at (UTC)", "field": "at", "align": "left"},
    {
        "name": "closest",
        "label": "Closest approach (UTC)",
        "field": "closest",
        "align": "left",
    },
    {
        "name": "closest_off_nadir",
        "label": "Closest off-nadir (°)",
        "field": "closest_off_nadir",
        "align": "right",
    },
    {
        "name": "sun_at_place",
        "label": "Sun at place (°)",
        "field": "sun_at_place",
        "align": "right",
    },
    {
        "name": "satellite_sun",
        "label": "Satellite in",
        "field": "satellite_sun",
        "align": "left",
    },
    {
        "name": "brightness",
        "label": "Brightness",
        "field": "brightness",
        "align": "left",
    },
]
# Compact outlined boxes, so they read as editable yet keep rows short.
_LOOK_CELL_SLOT: Final = r"""
<q-td :props="props">
  <q-input outlined dense hide-bottom-space type="number" min="-90" max="90"
    debounce="600" input-class="text-right" suffix="°"
    style="width: 6.5rem; display: inline-block" :model-value="props.row.look"
    @update:model-value="v => $parent.$emit(
      'edit', {n: props.row.n, field: 'look', v: v})" />
</q-td>
"""
_BRIGHTNESS_CELL_SLOT: Final = r"""
<q-td :props="props">
  <q-select outlined dense options-dense hide-bottom-space emit-value map-options
    style="width: 9.5rem" :model-value="props.row.brightness"
    :options="[{label: 'auto (' + props.row.auto + ')', value: 'auto'},
      {label: 'd (day)', value: 'd'}, {label: 'm (twilight)', value: 'm'},
      {label: 'n (night)', value: 'n'}]"
    @update:model-value="v => $parent.$emit(
      'edit', {n: props.row.n, field: 'brightness', v: v})" />
</q-td>
"""
"""camera_capture's mode per place; auto's (by the Sun's elevation there)
shown once counted."""


def _with_option(options: list[str], value: str) -> tuple[list[str], str]:
    """`options`, and `value` as one of them (matched case-insensitively, as
    the firmware does; else added, so an existing row's value still shows)."""
    match = next((o for o in options if o.lower() == value.strip().lower()), None)
    return (options, match) if match else ([*options, value], value)


def _open_telecommand_builder(  # noqa: C901, PLR0913, PLR0915 -- one dialog
    store: plan_ops.PlanOpsStore,
    who: Callable[[], str | None],
    uplink_aos: str | None,
    passes: dict[str, overpasses.Overpass],
    editing: dict[str, Any] | None,
    on_saved: Callable[[], None],
) -> None:
    """A telecommand, a field per argument (and per blob argument), checked as
    it's built: added as a new row to `uplink_aos`, or saved into `editing`."""
    if editing is not None:
        uplink_aos = editing["uplink_aos"]
    p = passes.get(uplink_aos) if uplink_aos else None
    aos, los = (p.aos, p.los) if p else (None, None)
    base = (
        {f: str(editing.get(f) or "") for f in plan_ops.EDITABLE_FIELDS}
        if editing
        else dict(plan_ops.FIELD_DEFAULTS)
    )
    parsed = builder.parse(base["telecommand"]) if editing else None
    arg_values: list[str] = []
    """The argument values, as typed or picked."""
    initial: list[str] = parsed[1] if parsed else []
    """An edited row's argument values, for the first render of its fields."""
    blob_box: list[ui.element] = []
    """Where exec_blob_from_fs's blob args go: a field per blob argument."""

    with ui.dialog() as dialog, ui.card().style("width: 70rem; max-width: 95vw"):
        where = f"{uplink_aos}Z" if uplink_aos else "Uplink later"
        ui.label(
            f"Edit row {editing['id']}'s telecommand ({where})"
            if editing
            else f"Add a telecommand to {where}"
        ).classes("font-bold")
        ui.label(
            "A field per argument, checked against the flight firmware's "
            f"({FIRMWARE_TAG}) rules as you go."
        ).classes("text-sm")
        if editing and parsed is None and base["telecommand"].strip():
            ui.label(
                f"Not a known telecommand, so starting afresh: {base['telecommand']}"
            ).classes("text-sm font-mono text-orange-10")
        tcmd_name = ui.select(
            sorted(TELECOMMANDS), label="Telecommand", with_input=True
        ).classes("w-full")
        tcmd_name.add_slot("option", _TCMD_OPTION_SLOT)
        search_by_words(tcmd_name)
        hide_risky = ui.switch("Hide advanced and dangerous telecommands").props(
            "dense"
        )
        hide_risky.tooltip("Hides expert, ground only and high risk telecommands")

        def _filter_telecommands() -> None:
            badges = builder.readiness_badges() if hide_risky.value else {}
            # The picked one stays: dropping it would clear its arguments.
            tcmd_name.set_options(
                [
                    n
                    for n in sorted(TELECOMMANDS)
                    if badges.get(n) in (None, "flight testing") or n == tcmd_name.value
                ]
            )

        hide_risky.on_value_change(_filter_telecommands)
        arg_fields = ui.column().classes("w-full gap-3")
        with ui.row().classes("w-full gap-4 no-wrap"):
            tsexec = (
                ui.input(
                    "tsexec Start (UTC)",
                    value=base["tsexec_start"],
                    placeholder="blank = on arrival; LOS + 50s; or a time",
                )
                .classes("flex-1")
                .tooltip(
                    "Blank or 0 runs it as soon as it arrives. LOS + 1m or "
                    "AOS - 30s are from the uplink pass; else yyyy-mm-dd hh:mm:ss."
                )
            )
            resp = ui.input("resp_fname (optional)", value=base["resp_fname"])
            resp.classes("flex-1")
            notes = ui.input("Notes", value=base["notes"]).classes("flex-1")
        for f in (tcmd_name, tsexec, resp, notes):
            f.props(_BOXED).classes("tcmd-mono")
        preview = ui.label().classes("font-mono text-sm break-all")
        issues_box = ui.column().classes("gap-0")

        def _show_built() -> None:
            """The telecommand as built so far, and what's wrong with it."""
            issues_box.clear()
            if not tcmd_name.value:
                preview.text = ""
                return
            row = base | {
                "telecommand": builder.compose(tcmd_name.value, arg_values),
                "resp_fname": resp.value or "",
            }
            preview.text = row["telecommand"]
            with issues_box:
                if not all(v.strip() for v in arg_values):
                    ui.label("Fill in every argument.").classes("text-sm")
                    return
                for issue in plan_ops.telecommand_issues(row):
                    error = issue.severity == "error"
                    ui.label(f"{'✖' if error else '⚠'} {issue.message}").classes(
                        "text-sm font-mono "
                        + ("text-negative" if error else "text-orange-10")
                    )

        def _set_arg(index: int, value: object) -> None:
            arg_values[index] = str(value or "")
            if tcmd_name.value == "exec_blob_from_fs" and index == 0:
                _render_blob()
            _show_built()

        def _boxed(field: ui.input | ui.select, hint: str) -> None:
            field.classes("w-full tcmd-mono").props(_BOXED)
            if hint:
                field.props["hint"] = hint

        def _render_blob() -> None:
            """A field per argument of the picked blob (or, for an unknown blob,
            one text field for them all)."""
            if not blob_box:
                return
            blob_box[0].clear()
            start, arg_values[2] = arg_values[2], ""
            blob = blob_spec.find(arg_values[0])
            with blob_box[0]:
                if blob is None or blob.any_args:
                    field = ui.input("Arg 2: Blob args (';'-separated)", value=start)
                    _boxed(
                        field, "unknown blob: not checked" if blob is None else "any"
                    )
                    field.on_value_change(lambda e: _set_arg(2, e.value))
                    arg_values[2] = start
                    return
                ui.label(f"Arg 2: {blob.doc}").classes("text-sm")
                parts = blob_spec.parse_args(blob, start)

                def _set_part(name: str, value: object) -> None:
                    v = value if isinstance(value, list) else [value or ""]
                    parts[name] = "|".join(map(str, v))
                    _set_arg(2, blob_spec.compose_args(blob, parts))

                n_required = len(blob.fields) - blob.optional
                specs = [(f, k >= n_required) for k, f in enumerate(blob.fields)]
                specs += [(f, True) for f in blob.kwargs]
                with ui.grid(columns=2).classes("w-full gap-x-4 gap-y-3"):
                    for f, optional in specs:
                        label = f.name + (" (optional)" if optional else "")
                        value = parts.get(f.name, "")
                        if (options := builder.blob_field_picklist(f)) is not None:
                            # A lone option (e.g. the "0" placeholder) is picked.
                            if len(options) == 1 and not value:
                                value = parts[f.name] = options[0]
                            picked: list[str] = []
                            for v in filter(None, value.split("|") if f.flags else []):
                                options, match = _with_option(options, v)
                                picked.append(match)
                            if value and not f.flags:
                                options, value = _with_option(options, value)
                            field = ui.select(
                                options,
                                label=label,
                                multiple=f.flags,
                                clearable=optional,
                                value=picked if f.flags else (value or None),
                            )
                        else:
                            field = ui.input(
                                label,
                                value=value,
                                validation=lambda v, f=f: (
                                    next(
                                        (
                                            i.message
                                            for i in blob_spec.check_field(f, v)
                                        ),
                                        None,
                                    )
                                    if v
                                    else None
                                ),
                            )
                        _boxed(field, builder.blob_field_hint(f))
                        field.on_value_change(lambda e, n=f.name: _set_part(n, e.value))
                arg_values[2] = blob_spec.compose_args(blob, parts)

        def _render_args() -> None:
            """A field (or picklist) per argument of the picked telecommand."""
            arg_fields.clear()
            blob_box.clear()
            name = tcmd_name.value or ""
            spec = TELECOMMANDS.get(name)
            args = spec.args if spec else ()
            start = list(initial) if len(initial) == len(args) else []
            initial.clear()  # Only for the first render: a new pick starts blank.
            arg_values[:] = start or [
                builder.arg_default(name, i) for i in range(len(args))
            ]
            with arg_fields:
                for i, arg in enumerate(args):
                    label = f"Arg {i}: {arg.doc}"
                    if name == "exec_blob_from_fs" and i == 2:  # noqa: PLR2004
                        blob_box.append(
                            ui.column().classes(
                                "w-full gap-3 pl-4 border-l-4 border-gray-300"
                            )
                        )
                        _render_blob()
                        continue
                    value = arg_values[i]
                    if picklist := builder.arg_picklist(name, i, arg):
                        options, other = picklist
                        if value:
                            options, value = _with_option(options, value)
                        field = ui.select(
                            options,
                            label=label,
                            with_input=True,
                            new_value_mode="add-unique" if other else None,
                            value=value or None,
                        )
                        search_by_words(field)
                        if not _CONFIG_BADGES.keys().isdisjoint(options):
                            field.add_slot("option", _TCMD_OPTION_SLOT)
                            with field.add_slot("append"):  # The picked one's.
                                ui.badge(color="grey-7").bind_text_from(
                                    field, "value", lambda v: _CONFIG_BADGES.get(v, "")
                                ).bind_visibility_from(
                                    field, "value", lambda v: v in _CONFIG_BADGES
                                )
                    else:
                        field = ui.input(
                            label,
                            value=value,
                            validation=lambda v, a=arg: (
                                builder.check_arg(a, v) if v else None
                            ),
                        )
                    _boxed(field, builder.arg_hint(arg))
                    field.on_value_change(lambda e, i=i: _set_arg(i, e.value))
            _show_built()

        tcmd_name.on_value_change(_render_args)
        resp.on_value_change(_show_built)

        def _save() -> None:
            if (user := who()) is None:
                return
            if not tcmd_name.value:
                ui.notify("Pick a telecommand.", type="warning")
                return
            try:
                row = builder.build_row(
                    tcmd_name.value,
                    arg_values,
                    tsexec_start=tsexec.value or "",
                    resp_fname=resp.value or "",
                    notes=notes.value or "",
                    aos=aos,
                    los=los,
                    base=base,
                )
                if editing is None:
                    store.add([row | {"uplink_aos": uplink_aos}], user)
                else:
                    store.update_fields(
                        [
                            (editing["id"], f, row[f])
                            for f in builder.BUILT_FIELDS
                            if row[f] != base[f]
                        ],
                        user,
                    )
            except (ValueError, plan_ops.PlanLockedError) as exc:
                ui.notify(f"Can't save: {exc}", type="negative", multi_line=True)
                return
            on_saved()
            dialog.delete()

        with ui.row():
            ui.button("Cancel", on_click=dialog.delete).props("flat")
            ui.button("Save" if editing else "Add row", on_click=_save)
        if parsed:
            tcmd_name.value = parsed[0]  # Renders its args, from `initial`.
    dialog.on("hide", dialog.delete)
    dialog.open()


def _open_autopopulate(  # noqa: C901, PLR0915
    data_dir: Path,
    store: plan_ops.PlanOpsStore,
    who: Callable[[], str | None],
    uplink_aos: str | None,
    passes: dict[str, overpasses.Overpass],
) -> None:
    start, end = _plan_window(uplink_aos, passes)
    files = plan_ops.load_incomplete_files(data_dir)
    # Downlink all can also try files agendas made, before any listing.
    commands = store.list_commands()
    week_files = plan_ops.load_planned_files(data_dir, commands, datetime.now(UTC))
    agenda_files = plan_ops.load_planned_files(
        data_dir, [c for c in commands if c["uplink_aos"] == uplink_aos]
    )
    scores: station_scores.StationScores | None = None  # Loaded when first needed.
    generation = 0  # Of the row count shown, so a stale count can't land last.

    # Inline, to beat Quasar's 560 px cap on dialog width.
    with ui.dialog() as dialog, ui.card().style("width: 80rem; max-width: 95vw"):
        ui.label(
            f"Add commands to {uplink_aos + 'Z' if uplink_aos else 'Uplink later'} "
            "agenda"
        ).classes("font-bold")
        # Defaults to the 24 h after the pass.
        with ui.row().classes("w-full gap-4 no-wrap items-center"):
            range_from = ui.input(
                "From (UTC)", value=f"{start:%Y-%m-%d %H:%M}"
            ).classes("flex-1")
            from_back = ui.button("- pass").props("flat dense no-caps")
            from_back.tooltip("From: back to the previous uplink pass's LOS")
            from_on = ui.button("+ pass").props("flat dense no-caps")
            from_on.tooltip("From: on to the next uplink pass's LOS")
            range_span = ui.label().classes("text-sm text-gray-600 text-center w-28")
            range_to = ui.input("To (UTC)", value=f"{end:%Y-%m-%d %H:%M}").classes(
                "flex-1"
            )
            to_back = ui.button("- pass").props("flat dense no-caps")
            to_back.tooltip("To: back to the previous uplink pass's AOS")
            to_on = ui.button("+ pass").props("flat dense no-caps")
            to_on.tooltip("To: on to the next uplink pass's AOS")

        def _show_range() -> None:
            """The span between From and To, and under each, where it falls
            against the uplink passes."""
            try:
                a, b = _time_range(range_from.value or "", range_to.value or "")
            except ValueError as exc:
                range_span.text = str(exc)
                hints = ("", "")
            else:
                range_span.text = f"← {_span(b - a)} →"
                hints = (_near_pass(a, passes), _near_pass(b, passes))
            for field, hint in zip((range_from, range_to), hints, strict=True):
                field.props["hint"] = hint
                field.update()

        def _step(*, to: bool, forward: bool) -> None:
            try:
                a, b = _time_range(range_from.value or "", range_to.value or "")
            except ValueError as exc:
                ui.notify(str(exc), type="warning")
                return
            if to:
                new = _uplink_pass_aos(passes, b, forward=forward)
                ok = new is not None and new > a
            else:
                new = _uplink_pass_los(passes, a, forward=forward)
                ok = new is not None and new < b
            if new is None or not ok:
                ui.notify(
                    f"No uplink pass to move {'To' if to else 'From'} to"
                    + (
                        ""
                        if new is None
                        else f" without passing {'From' if to else 'To'}"
                    )
                    + ".",
                    type="warning",
                )
                return
            (range_to if to else range_from).value = f"{new:%Y-%m-%d %H:%M}"

        from_back.on_click(lambda: _step(to=False, forward=False))
        from_on.on_click(lambda: _step(to=False, forward=True))
        to_back.on_click(lambda: _step(to=True, forward=False))
        to_on.on_click(lambda: _step(to=True, forward=True))
        range_from.on_value_change(_show_range)
        range_to.on_value_change(_show_range)
        _show_range()
        # Tabs down the side: across, they'd overflow the dialog.
        body = ui.row().classes("w-full no-wrap gap-0 items-stretch")
        with (
            body,
            ui.tabs().props(
                "vertical no-caps dense active-color=primary active-bg-color=blue-1 "
                "indicator-color=primary"
            ) as tabs,
        ):
            tabs.classes("side-tabs shrink-0").style("width: 12rem")
            _tab_group("General")
            recipe_tab = ui.tab("Recipes")
            windows_tab = ui.tab("SatNOGS windows")
            _tab_group("Camera")
            region_photo_tab = ui.tab("Aurora/STEVE")
            place_photo_tab = ui.tab("Photo of a place")
            calib_photo_tab = ui.tab("Calibration photos")
            _tab_group("Files on the satellite")
            all_tab = ui.tab("Downlink all missing files")
            downlink_tab = ui.tab("Downlink a missing chunk")
            list_dirs_tab = ui.tab("List directories")
            delete_tab = ui.tab("Delete downlinked")
        with body:  # The panels, and under them the count and buttons.
            # Its border divides them, full height (the tabs don't stretch).
            right = ui.column().classes("min-w-0 flex-1 gap-0 border-l")
        with (
            right,
            ui.tab_panels(tabs, value=recipe_tab, animated=False).classes(
                "w-full"
            ) as panels,
        ):
            with ui.tab_panel(recipe_tab):
                ui.label(
                    "A saved set of commands, timed from the uplink pass (e.g. "
                    "LOS + 50s). Save your own from the sheet: select rows, then "
                    "Save as recipe."
                ).classes("text-sm")
                with ui.row().classes("w-full gap-4 no-wrap items-center"):
                    recipe = ui.select({}, label="Recipe").classes("flex-1")
                    shift = ui.input(
                        "Shift all times by", placeholder="e.g. 2h 30m or -5 min"
                    ).classes("w-56")
                    delete_recipe = (
                        ui.button(icon="delete", color="negative")
                        .props("flat dense round")
                        .tooltip("Delete this saved recipe")
                    )
                recipe_notes = ui.label().classes("text-sm italic")
                recipe_table = (
                    ui.table(
                        columns=[
                            {"name": k, "label": label, "field": k, "align": "left"}
                            for k, label in (
                                ("mode", "Mode"),
                                ("tsexec_start", "tsexec Start"),
                                ("tsexec_end", "tsexec End"),
                                ("interval", "Interval"),
                                ("telecommand", "Telecommand"),
                                ("notes", "Notes"),
                            )
                        ],
                        rows=[],
                    )
                    .props("dense flat virtual-scroll")
                    .classes("w-full")
                    # Max, not fixed like the other tabs': short recipes stay short.
                    .style("max-height: 20rem")
                )
            with ui.tab_panel(windows_tab):
                ui.label(
                    "An Interval row per ticked SatNOGS window in the time range, "
                    "with only its times filled in."
                ).classes("text-sm")
                windows_table = ui.table(
                    columns=[
                        {"name": k, "label": label, "field": k, "sortable": True}
                        for k, label in (
                            ("stations", "Stations"),
                            ("start", "Start (UTC)"),
                            ("end", "End (UTC)"),
                            ("duration", "Duration"),
                            ("countries", "Countries"),
                        )
                    ],
                    # Long country lists wrap, rather than widen it off-screen.
                    column_defaults={"align": "left"},
                    rows=[],
                    row_key="start",
                    selection="multiple",
                ).classes("w-full")
                windows_table.props("dense virtual-scroll wrap-cells").style(
                    "height: 20rem"
                )
                windows_info = ui.label().classes("text-sm text-gray-600")
            with ui.tab_panel(downlink_tab):
                ui.label(
                    "Downlinks one chunk over and over during every SatNOGS "
                    "window in the time range, every chunk length / "
                    f"{plan_ops.DOWNLINK_BYTES_PER_SEC} B/s + the pause between "
                    "repeats."
                ).classes("text-sm")
                with ui.row().classes("w-full gap-4 no-wrap"):
                    chunk_bytes = ui.number(
                        "Chunk size (B)",
                        value=plan_ops.DEFAULT_CHUNK_BYTES,
                        min=1,
                        step=1000,
                        precision=0,
                    )
                    chunk_overhead = _overhead_number()
                # Type part of a path to filter the list.
                chunk = ui.select({}, label="Missing chunk", with_input=True).classes(
                    "w-full"
                )
                search_by_words(chunk)
            with ui.tab_panel(all_tab):
                ui.label(
                    "Downlinks every ticked file -- whole, unless it's over the "
                    "chunk size: then just its missing chunks -- whenever a "
                    "packet is likely enough to be heard: by one good station "
                    "with the satellite high in its sky, or by several poorer "
                    "ones (see Station scores). Files, times and repeats are "
                    "picked to finish the most bytes per second of airtime. "
                    "Untick files to leave them out."
                ).classes("text-sm")
                all_paths = ui.input(
                    "Paths containing (blank = all)", value="camera/"
                ).classes("w-full")
                with ui.row().classes("w-full gap-4 items-center"):
                    ui.label("Files:").classes("text-sm")
                    all_seen = ui.checkbox("Seen on the satellite", value=True)
                    all_week = ui.checkbox(
                        "From the last "
                        f"{plan_ops.PLANNED_FILE_MAX_AGE.days} days' agendas",
                        value=True,
                    ).tooltip(
                        "MPI recordings and photos run in that time, that no "
                        "listing or response has mentioned yet; sizes guessed."
                    )
                    all_agenda = ui.checkbox("From this agenda").tooltip(
                        "This agenda's MPI recordings and photos, run yet or not, "
                        "that no listing or response has mentioned yet; sizes "
                        "guessed. Each is downlinked only after it's made."
                    )
                with ui.row().classes("w-full gap-4 no-wrap"):
                    all_chunk_bytes = ui.number(
                        "Chunk size (B)",
                        value=plan_ops.DEFAULT_CHUNK_BYTES,
                        min=1,
                        step=1000,
                        precision=0,
                    ).classes("flex-1")
                    min_chance = (
                        ui.number(
                            "Min chance to hear a packet",
                            value=round(plan_ops.MIN_HEARING_CHANCE * 100),
                            min=1,
                            max=100,
                            precision=0,
                            suffix="%",
                        )
                        .classes("flex-1")
                        .tooltip(
                            "By any station listening. Higher sends fewer "
                            "telecommands, but takes longer to get every file."
                        )
                    )
                    gap_sec = ui.number(
                        "Gap between files (s)",
                        value=plan_ops.DOWNLINK_GAP_SEC,
                        min=0,
                        precision=0,
                    ).classes("flex-1")
                with ui.row().classes("w-full gap-4 no-wrap"):
                    max_repeats = ui.number(
                        "Max repeats", value=10, min=1, precision=0
                    ).classes("flex-1")
                    min_image_bytes = ui.number(
                        "Skip .img/.jpg under (B)",
                        value=plan_ops.DEFAULT_MIN_IMAGE_BYTES,
                        min=0,
                        precision=0,
                    ).classes("flex-1")
                    all_overhead = _overhead_number().classes("flex-1")
                all_table = ui.table(
                    columns=[
                        {
                            "name": k,
                            "label": label,
                            "field": k,
                            "sortable": True,
                            "align": align,
                        }
                        for k, label, align in (
                            ("path", "File", "left"),
                            ("bytes", "To downlink (B)", "right"),
                            ("chunks", "Chunks", "right"),
                            ("planned", "Chunks that fit", "right"),
                            ("downlinks", "Downlinks, with repeats", "right"),
                            ("first", "First downlink (UTC)", "left"),
                        )
                    ],
                    rows=[],
                    row_key="path",
                    selection="multiple",
                ).classes("w-full")
                all_table.props("dense virtual-scroll").style("height: 20rem")
                with ui.expansion("Station scores").classes("w-full"):
                    ui.label(
                        "Share of the satellite's beacons each station heard "
                        "while observing, over the last "
                        f"{station_scores.STATION_SCORE_HISTORY.days} days. "
                        "Unlisted stations are assumed average."
                    ).classes("text-sm")
                    score_table = ui.table(
                        columns=[
                            {"name": k, "label": label, "field": k, "sortable": True}
                            for k, label in (
                                ("station_name", "Station"),
                                ("ground_station", "ID"),
                                ("score", "Score"),
                                ("low", "At 10-20°"),
                                ("high", "Over 60°"),
                                ("observations", "Observations"),
                                ("sent", "Beacons sent"),
                                ("heard", "Beacons heard"),
                            )
                        ],
                        rows=[],
                        row_key="ground_station",
                    ).classes("w-full")
                    score_table.props("dense virtual-scroll").style("height: 20rem")
            with ui.tab_panel(list_dirs_tab):
                ui.label(
                    "Lists each ticked folder the dashboard's file listing knows "
                    "of on the satellite, a page of entries at a time (plus a "
                    "spare page, for entries added since): an Interval row per "
                    "listing, times left to fill in (start them "
                    f"{plan_ops.LISTING_SPACING_SEC} s apart)."
                ).classes("text-sm")
                list_page = ui.number(
                    "Entries per listing",
                    value=plan_ops.DEFAULT_LISTING_PAGE,
                    min=1,
                    precision=0,
                )
                dirs_table = ui.table(
                    columns=[
                        {"name": k, "label": label, "field": k, "sortable": True}
                        for k, label in (
                            ("path", "Folder"),
                            ("entries", "Known entries"),
                            ("listings", "Listings"),
                        )
                    ],
                    column_defaults={"align": "left"},
                    rows=[],
                    row_key="path",
                    selection="multiple",
                ).classes("w-full")
                dirs_table.props("dense virtual-scroll").style("height: 20rem")
                dirs_info = ui.label().classes("text-sm text-gray-600")
            with ui.tab_panel(delete_tab):
                ui.label(
                    "Deletes each ticked file from the satellite, as soon as "
                    "uplinked: files downlinked whole, reassembled and matching "
                    "the satellite's SHA-256, still on it (by the latest "
                    "listing) and not already being deleted in the plan."
                ).classes("text-sm")
                delete_paths = ui.input(
                    "Paths containing (blank = all)", value="camera/"
                ).classes("w-full")
                delete_table = ui.table(
                    columns=[
                        {"name": k, "label": label, "field": k, "sortable": True}
                        for k, label in (
                            ("path", "File"),
                            ("size", "Size (B)"),
                            ("downlinked", "Last downlinked (UTC)"),
                        )
                    ],
                    column_defaults={"align": "left"},
                    rows=[],
                    row_key="path",
                    selection="multiple",
                ).classes("w-full")
                delete_table.props("dense virtual-scroll").style("height: 20rem")
            with ui.tab_panel(region_photo_tab):
                ui.label(
                    "On each nighttime crossing of the regions (as the MPI ops "
                    "planner defines them), takes a photo every so often, then "
                    "sun tracking again once out of eclipse (or stays as it is, "
                    "if sun tracking would last under "
                    f"{plan_ops.MIN_SUN_TRACKING_SEC / 60:g} min). Fixed attitude "
                    "(mode 5) holds the angles below; point tracking (mode 7) "
                    "aims each photo at the "
                    "Aurora/STEVE right under the satellite, the next target 15 s "
                    "after each capture. Either starts "
                    f"{plan_ops.ADCS_SETTLE_SEC / 60:g} min before a pass's first "
                    "photo, to settle. Tracking aims at "
                    + ", ".join(
                        f"{plan_ops.REGION_LABELS[name]} {km:g} km up"
                        for name, km in pointing.EMISSION_HEIGHT_KM.items()
                    )
                    + "."
                ).classes("text-sm")
                with ui.row().classes("w-full gap-4 items-end"):
                    photo_pointing = ui.toggle(
                        {
                            "fixed": "Fixed attitude",
                            "track": "Point tracking",
                            "sweep": "Roll sweep",
                        },
                        value="fixed",
                    ).props(_TOGGLE_PROPS)
                    with (
                        ui.row()
                        .classes("gap-4 items-end")
                        .bind_visibility_from(photo_pointing, "value", value="fixed")
                    ):
                        photo_rpy = [
                            ui.number(
                                axis, value=0, min=-90, max=90, precision=1, suffix="°"
                            ).classes("w-20")
                            for axis in ("Roll", "Pitch", "Yaw")
                        ]
                        ui.icon("info_outline", size="xs").classes(
                            "text-gray-500 mb-2"
                        ).tooltip(
                            "Commanded, in the orbit frame: all 0 looks straight "
                            "down, positive roll left of the track, positive pitch "
                            "forward. Yaw's sign on the satellite is unverified."
                        )
                ui.label(
                    "Roll sweep (mode 5): commands roll to "
                    f"\u00b1{plan_ops.SWEEP_COMMAND_DEG}° in turn, reversing every "
                    f"{plan_ops.SWEEP_LEG_SEC} s, so it swings about ±56° "
                    "(73° at first) and passes the photos' rolls ("
                    + ", ".join(
                        f"{r:g}°" for r in sorted({r for r, _ in plan_ops.SWEEP_PHOTOS})
                    )
                    + ") at about 5°/s. One photo per swing: a capture holds up "
                    "other commands for up to 14 s. From a model, checked in "
                    "flight only up to 1°/s."
                ).classes("text-sm").bind_visibility_from(
                    photo_pointing, "value", value="sweep"
                )
                with ui.row().classes("w-full gap-4 no-wrap items-end"):
                    photo_regions = ui.select(
                        plan_ops.REGION_LABELS,
                        value=list(plan_ops.AURORA_REGIONS),
                        multiple=True,
                        label="Regions",
                    ).classes("flex-1")
                    photo_hemispheres = ui.select(
                        ["north", "south"],
                        value=["north", "south"],
                        multiple=True,
                        label="Hemispheres",
                    ).classes("flex-1")
                    night_sun = ui.number(
                        "Night: Sun below", value=-12, max=0, suffix="°"
                    ).classes("w-36")
                with ui.row().classes("w-full gap-4 items-end"):
                    photo_every = (
                        ui.number(
                            "Photo every", value=60, min=1, precision=0, suffix="s"
                        )
                        .classes("w-28")
                        .bind_visibility_from(
                            photo_pointing, "value", lambda v: v != "sweep"
                        )
                    )
                    photo_setup_lead = (
                        ui.number(
                            "Setup lead", value=10, min=0, precision=0, suffix="s"
                        )
                        .classes("w-28")
                        .tooltip(
                            "camera_setup this long before each capture (v3: a "
                            "pass's first). Photo every must be at least 5 s "
                            "(10 s with new daily folders), or 20 s with point "
                            "tracking (the next target 15 s after a capture, "
                            "then 5 s); with v2, this + that."
                        )
                        .bind_visibility_from(
                            photo_pointing, "value", lambda v: v != "sweep"
                        )
                    )
                    photo_folder = (
                        ui.select(_PHOTO_FOLDERS, value="day", label="Folder")
                        .classes("w-44")
                        .tooltip(
                            "camera/yyyy-mm-dd/ gets an fs_make_directory 5 s before "
                            "each of its first 3 photos"
                        )
                    )
                    photo_blob = _capture_blob_select().classes("w-64")
                    photo_setup = _camera_setup_checkbox(photo_blob)
            with ui.tab_panel(place_photo_tab):
                ui.label(
                    "A tracked photo of each place, in order: on the first pass "
                    "(after the last place's) that sees it at about its forward "
                    "off-nadir angle on approach, or after passing if negative "
                    "(else the closest). Places sun tracking would last under "
                    f"{plan_ops.MIN_SUN_TRACKING_SEC / 60:g} min between share "
                    "a point-tracking pass."
                ).classes("text-sm")
                with ui.row().classes("w-full gap-4 no-wrap"):
                    places = (
                        ui.textarea(
                            "Places: latitude, longitude[, height m] per line",
                            value="53.5, -113.5, 0",
                        )
                        # Collapses to one line until focused, like the pass notes.
                        .classes("flex-1 pass-note")
                        .props("dense autogrow rows=1")
                        .tooltip(
                            "Paste columns from a spreadsheet, or type; tabs, "
                            "commas or spaces between. Geodetic (WGS84, as on maps "
                            "and GPS). Height above the WGS84 ellipsoid, not sea "
                            "level (Edmonton's sea level is ~16 m below it); e.g. "
                            "110000 for green aurora. Planned in this order, each "
                            "after the one before."
                        )
                    )
                    place_mode_lead = (
                        ui.number(
                            "Point tracking to capture (s)",
                            value=plan_ops.ADCS_SETTLE_SEC,
                            min=5,
                            precision=0,
                        )
                        .classes("flex-1")
                        .tooltip(
                            "Tracking mode this long before the capture (its target "
                            "5 s before that), to settle on the place. At least "
                            "setup to capture + 5 s: tracking mode first."
                        )
                    )
                    place_setup_lead = (
                        ui.number("Setup to capture (s)", value=10, min=0, precision=0)
                        .classes("flex-1")
                        .tooltip(
                            "camera_setup this long before each capture (v3: "
                            "before each place's; it's a pass of its own)."
                        )
                    )
                with ui.row().classes("w-full gap-4 no-wrap items-center"):
                    place_folder = ui.select(
                        _PHOTO_FOLDERS, value="month", label="Folder"
                    ).tooltip(
                        "camera/yyyy-mm-dd/ gets an fs_make_directory 5 s before "
                        "each of its first 3 photos"
                    )
                    place_blob = _capture_blob_select()
                    place_setup = _camera_setup_checkbox(place_blob)
                places_error = ui.label().classes(
                    "text-sm text-negative whitespace-pre-line"
                )
                place_table = (
                    ui.table(columns=_PLACES_COLUMNS, rows=[], row_key="n")
                    .classes("w-full")
                    # Wrapped headers fit it beside the tabs.
                    .props("dense flat bordered hide-bottom wrap-cells")
                    # Max, so the header and below stay in view with many places.
                    .style("max-height: 20rem")
                )
                place_table.add_slot("body-cell-brightness", _BRIGHTNESS_CELL_SLOT)
                place_table.add_slot("body-cell-look", _LOOK_CELL_SLOT)
                ui.label(
                    "As parsed. Forward "
                    "off-nadir: the angle off straight down to aim for while "
                    "the satellite approaches the place (forward-looking): 0 "
                    f"= overhead, ~{pointing.horizon_off_nadir_deg(500):.0f} "
                    "= the horizon (Earth's curve and space behind); negative "
                    "looks back after it has flown past. Est. "
                    "off-nadir: what the planner's chosen pass gets (the "
                    "closest pass, if none gets within 5°). Closest approach: "
                    "when that pass is nearest overhead, and how far off nadir "
                    "then. Sun at place: its elevation at the photo. Satellite "
                    "in: sun, Earth's shadow (umbra) or partly (penumbra). "
                    "Brightness: auto "
                    "is by the Sun's elevation at the place (up = d, to -6° "
                    "= m, else n)."
                ).classes("text-xs text-grey-7")
            with ui.tab_panel(calib_photo_tab):
                with ui.row().classes("items-center gap-1 text-sm text-gray-600"):
                    ui.label(
                        "Bursts of photos at a fixed attitude (mode 5), to "
                        "calibrate the Image Map's camera model."
                    )
                    ui.icon("info_outline", size="xs").tooltip(
                        "Each burst is its own pass, centred where the picture's "
                        "centre meets the spot. Nadir measures the delay from "
                        "capture trigger to exposure (point tracking hides it); "
                        "yaw alone and roll alone tell which one the picture's "
                        "rotation follows."
                    )
                with ui.grid(columns=2).classes("w-full gap-x-10 gap-y-5 mt-2"):
                    with ui.column().classes("gap-2"):
                        _section_label("Where")
                        calib_coast = ui.toggle(
                            {"coast": "Coastline spots", "places": "My places"},
                            value="coast",
                        ).props(_TOGGLE_PROPS)
                        with (
                            ui.row()
                            .classes("gap-4 items-end")
                            .bind_visibility_from(calib_coast, "value", _is_coast)
                        ):
                            calib_passes = (
                                ui.number("Spots", value=3, min=1, precision=0)
                                .classes("w-20")
                                .tooltip("Coastline spots to visit, one pass each.")
                            )
                            calib_max_lat = (
                                ui.number(
                                    "Latitude within ±",
                                    value=plan_ops.COAST_MAX_LAT_DEG,
                                    min=0,
                                    max=90,
                                    precision=0,
                                    suffix="°",
                                )
                                .classes("w-32")
                                .tooltip(
                                    "Past ~65°, most coasts are ice against sea ice."
                                )
                            )
                            ui.icon("info_outline", size="xs").classes(
                                "text-gray-500 mb-2"
                            ).tooltip(
                                "Natural Earth's 1:50m coastline: the first "
                                "crossing of the picture's centre each time, "
                                f"with the Sun {plan_ops.MIN_COAST_SUN_DEG:g}° up "
                                "there (or, unless Daylight only, the Moon up)."
                            )
                        calib_places = (
                            ui.textarea(
                                "Latitude, longitude per line",
                                value="29.95, 32.55",
                            )
                            .classes("w-full")
                            .props("dense autogrow rows=2")
                            .bind_visibility_from(
                                calib_coast, "value", lambda v: not _is_coast(v)
                            )
                            .tooltip(
                                "Geodetic (WGS84). Sharp coastlines likely clear: "
                                "desert coasts by day, snowy coasts by a bright "
                                "Moon. Planned in this order, each after the one "
                                "before's sun tracking has run "
                                f"{plan_ops.MIN_SUN_TRACKING_SEC / 60:g} min."
                            )
                        )
                        calib_total = ui.label().classes("text-xs text-gray-500")
                    with ui.column().classes("gap-2"):
                        _section_label("Attitude")
                        calib_attitude = ui.toggle(
                            {
                                k: label
                                for k, (_, label, _) in (
                                    plan_ops.CALIBRATION_ATTITUDES.items()
                                )
                            },
                            value="nadir",
                            clearable=True,
                        ).props(_TOGGLE_PROPS)
                        with ui.row().classes("gap-4 items-end"):
                            calib_rpy = [
                                ui.number(
                                    axis,
                                    value=0,
                                    min=-90,
                                    max=90,
                                    precision=1,
                                    suffix="°",
                                ).classes("w-20")
                                for axis in ("Roll", "Pitch", "Yaw")
                            ]
                            ui.icon("info_outline", size="xs").classes(
                                "text-gray-500 mb-2"
                            ).tooltip(
                                "Commanded, in the orbit frame: positive roll "
                                "looks left of the track, positive pitch forward. "
                                "Yaw's sign on the satellite is unverified."
                            )
                        calib_purpose = ui.label().classes("text-xs text-gray-500")
                    with ui.column().classes("gap-2"):
                        _section_label("Burst")
                        with ui.row().classes("gap-4 items-end"):
                            calib_photos = ui.number(
                                "Photos", value=3, min=1, precision=0
                            ).classes("w-20")
                            calib_every = ui.number(
                                "Every", value=20, min=5, precision=0, suffix="s"
                            ).classes("w-20")
                            calib_settle = (
                                ui.number(
                                    "Settle",
                                    value=plan_ops.ADCS_SETTLE_SEC,
                                    min=15,
                                    precision=0,
                                    suffix="s",
                                )
                                .classes("w-20")
                                .tooltip(
                                    "The attitude is commanded this long before "
                                    "the first photo (mode 5 5 s before that), to "
                                    "slew and settle."
                                )
                            )
                            calib_setup_lead = (
                                ui.number(
                                    "Setup lead",
                                    value=10,
                                    min=0,
                                    precision=0,
                                    suffix="s",
                                )
                                .classes("w-24")
                                .tooltip("camera_setup() this long before a photo.")
                            )
                        calib_day = ui.switch("Daylight only", value=True).tooltip(
                            "Only with the Sun up at the spot. Off for moonlit "
                            "snow (the notes give the Moon)."
                        )
                    with ui.column().classes("gap-2"):
                        _section_label("Camera")
                        with ui.row().classes("gap-4 items-end"):
                            calib_folder = ui.select(
                                _PHOTO_FOLDERS, value="day", label="Folder"
                            ).classes("w-44")
                            calib_blob = _capture_blob_select().classes("w-64")
                        calib_setup = _camera_setup_checkbox(calib_blob)
                calib_result = ui.column().classes("gap-1 mt-4")
        with right, ui.row().classes("w-full items-end no-wrap gap-4 px-4 pt-2"):
            with ui.row().classes("flex-1 min-w-0 items-center no-wrap gap-2"):
                count_spinner = ui.spinner()
                count = ui.label().classes("text-sm whitespace-pre-line")
            actions = ui.row().classes("shrink-0 gap-2")  # Filled at the end.

        def _on(tab: ui.tab) -> bool:
            return panels.value in {tab, tab.props["name"]}

        recipes: dict[str, dict[str, Any]] = {}

        def _refresh_recipes() -> None:
            recipes.clear()
            for r in plan_recipes.BUILTIN_RECIPES:
                recipes[f"builtin:{r['name']}"] = r
            for r in store.list_recipes():
                recipes[f"saved:{r['name']}"] = r
            recipe.set_options(
                {
                    key: r["name"]
                    if key.startswith("builtin:")
                    else f"{r['name']} (saved by {r['updated_by']})"
                    for key, r in recipes.items()
                }
            )
            if recipe.value not in recipes:
                recipe.value = next(iter(recipes), None)
            _show_recipe()

        def _show_recipe() -> None:
            r = recipes.get(recipe.value or "")
            recipe_notes.text = r["notes"] if r else ""
            recipe_table.rows = [
                {"id": i} | row for i, row in enumerate(r["rows"] if r else [])
            ]
            delete_recipe.set_visibility(bool(r) and recipe.value.startswith("saved:"))

        async def _delete_recipe() -> None:
            r = recipes.get(recipe.value or "")
            if r is None or who() is None:
                return
            with ui.dialog() as confirm, ui.card():
                ui.label(f"Delete the recipe {r['name']!r} for everyone?")
                with ui.row():
                    ui.button("Cancel", on_click=confirm.close).props("flat")
                    ui.button(
                        "Delete", color="negative", on_click=lambda: confirm.submit(1)
                    )
            confirmed = await confirm == 1
            confirm.delete()
            if confirmed and who() is not None:  # Again: the dialog may sit open.
                store.delete_recipe(r["name"])
                _refresh_recipes()

        delete_recipe.on_click(_delete_recipe)
        recipe.on_value_change(_show_recipe)

        def _tle_params() -> str:
            """The latest TLE, as `adcs_set_sgp4_orbit_params`' arguments."""
            tle = overpasses.load_latest_tle(data_dir, overpasses.DEFAULT_NORAD_ID)
            line1, line2 = tle.lines()
            params = cts1_tle_formatter.extract_orbit_parameters(
                cts1_tle_formatter.Tle(name=tle.name, line1=line1, line2=line2)
            )
            return ",".join(params.to_args_list())

        def _refresh_chunks() -> None:
            """The chunk options for the chunk size, most recent file first."""
            try:
                targets = plan_ops.missing_chunk_targets(
                    files, int(chunk_bytes.value or 0)
                )
            except ValueError:
                targets = []
            options = {}
            for t in targets:
                path, offset, length = t.rsplit(";", 2)
                options[t] = f"{path}, bytes {int(offset):,} + {int(length):,}"
            chunk.set_options(options)
            if chunk.value not in options:
                chunk.value = next(iter(options), None)

        async def _scores() -> station_scores.StationScores | None:
            """None: shutting down."""
            nonlocal scores
            if scores is None:
                scores = await run.io_bound(station_scores.station_scores, data_dir)
                if scores is not None:
                    score_table.rows = scores.table.with_columns(
                        pl.col("score", "low", "high").round(3)
                    ).to_dicts()
            return scores

        def _missing_files() -> pl.DataFrame:
            """The missing files Downlink all's Files checkboxes pick."""
            picked = (
                (files, all_seen),
                (week_files, all_week),
                (agenda_files, all_agenda),
            )
            return pl.concat(
                [f for f, on in picked if on.value] or [files.clear()]
            ).unique("file_path", keep="first", maintain_order=True)

        all_unticked: set[str] = set()  # Paths; kept while filtered out.

        def _matching_targets() -> list[tuple[str, int]]:
            """The missing files' targets, but ones Downlink all's path and
            size inputs leave out."""
            return [
                (target, length)
                for target, length in plan_ops.downlink_targets(
                    _missing_files(),
                    int(all_chunk_bytes.value or 0),
                    int(min_image_bytes.value or 0),
                )
                if (all_paths.value or "") in target.split(";", 1)[0]
            ]

        def _all_targets() -> list[tuple[str, int]]:
            """What Downlink all tries to fit: the ticked files' targets."""
            return [
                t
                for t in _matching_targets()
                if t[0].split(";", 1)[0] not in all_unticked
            ]

        def _show_all_files(rows: list[dict[str, Any]] | None = None) -> None:
            """The matching files, with what `rows` plan for the ticked ones
            (blank if not given: not worked out yet)."""
            try:
                table = plan_ops.downlink_file_table(rows or [], _matching_targets())
            except ValueError:  # A bad chunk size: `_count` says so.
                table = []
            for f in table:
                if rows is None or f["path"] in all_unticked:
                    f.update(planned="", downlinks="", first="")
            all_table.rows = table
            all_table.selected = [f for f in table if f["path"] not in all_unticked]
            all_table.update()

        def _on_all_ticked() -> None:
            ticked = {f["path"] for f in all_table.selected}
            all_unticked.difference_update(ticked)
            all_unticked.update({f["path"] for f in all_table.rows} - ticked)

        def _calib_rpy() -> tuple[float, float, float]:
            roll, pitch, yaw = (float(f.value or 0) for f in calib_rpy)
            return roll, pitch, yaw

        def _photo_rpy() -> tuple[float, float, float] | None:
            """The Aurora/STEVE tab's fixed attitude, if that's chosen."""
            if photo_pointing.value != "fixed":
                return None
            roll, pitch, yaw = (float(f.value or 0) for f in photo_rpy)
            return roll, pitch, yaw

        async def _calibration_rows(
            tle: sk.TLE, start: datetime, end: datetime
        ) -> list[dict[str, Any]]:
            """The calibration tab's rows, with a line per place of when (or
            why not) in `calib_result`."""
            bad: list[str] = []
            coast = _is_coast(calib_coast.value)
            places_ = (
                [] if coast else plan_ops.parse_places(calib_places.value or "", bad)
            )
            if bad:
                raise ValueError(bad[0])
            problems: list[str] = []
            details: list[dict[str, Any]] = []
            rows = await run.io_bound(
                plan_ops.calibration_photo_rows,
                tle,
                start,
                end,
                places=[(lat, lon) for lat, lon, _ in places_],
                coast_passes=int(calib_passes.value or 0) if coast else 0,
                coast_max_lat_deg=float(
                    plan_ops.COAST_MAX_LAT_DEG
                    if calib_max_lat.value is None
                    else calib_max_lat.value
                ),
                rpy_deg=_calib_rpy(),
                photos=int(calib_photos.value or 1),
                every_sec=float(calib_every.value or 0),
                settle_sec=float(calib_settle.value or 0),
                setup_lead_sec=float(calib_setup_lead.value or 0),
                daylight_only=bool(calib_day.value),
                daily_folders=calib_folder.value == "day",
                capture_blob=calib_blob.value,
                camera_setup=bool(calib_setup.value),
                problems=problems,
                details=details,
            )
            _show_calibration_spots(calib_result, problems, details, coast=coast)
            return rows or []

        async def _build() -> list[dict[str, Any]]:  # noqa: C901, PLR0911, PLR0912 -- one per tab
            """The rows Populate adds, for the current tab and inputs."""
            if _on(recipe_tab):
                if (r := recipes.get(recipe.value or "")) is None:
                    return []
                p = passes.get(uplink_aos) if uplink_aos else None
                return plan_recipes.recipe_rows(
                    r,
                    p and p.aos,
                    p and p.los,
                    shift_sec=plan_ops.offset_seconds(shift.value or ""),
                    tle_params=_tle_params,
                )
            if _on(delete_tab):
                ticked = {r["path"] for r in delete_table.selected}
                return plan_ops.delete_file_rows(
                    r["path"] for r in delete_table.rows if r["path"] in ticked
                )
            if _on(list_dirs_tab):
                ticked = {r["path"] for r in dirs_table.selected}
                return plan_ops.list_directory_rows(
                    {d: n for d, n in dir_entries.items() if (d or "/") in ticked},
                    int(list_page.value or 0),
                )
            start, end = _time_range(range_from.value or "", range_to.value or "")
            if _on(all_tab):
                if (scored := await _scores()) is None:
                    return []
                chance = await run.io_bound(
                    station_scores.hearing_chance, data_dir, scored, start, end
                )
                if chance is None:
                    return []
                rows = await run.io_bound(
                    plan_ops.downlink_all_rows,
                    chance,
                    _all_targets(),
                    start,
                    end,
                    min_chance=float(min_chance.value or 1) / 100,
                    gap_sec=int(gap_sec.value or 0),
                    max_repeats=int(max_repeats.value or 1),
                    made_at=plan_ops.file_made_times(commands),
                    overhead_sec=int(all_overhead.value or 0),
                )
                return rows or []  # None: shutting down.
            if _on(windows_tab):
                ticked = {r["start"] for r in windows_table.selected}
                return plan_ops.satnogs_window_rows(
                    [
                        w
                        for w in plan_ops.load_satnogs_windows(data_dir, start, end)
                        if plan_ops.format_time(w[0]) in ticked
                    ]
                )
            if _on(downlink_tab):
                if not chunk.value:
                    return []
                return plan_ops.satnogs_downlink_rows(
                    plan_ops.load_satnogs_windows(data_dir, start, end),
                    chunk.value,
                    int(chunk_overhead.value or 0),
                )
            tle = overpasses.load_latest_tle(
                data_dir, overpasses.DEFAULT_NORAD_ID
            ).to_satkit()
            if _on(calib_photo_tab):
                return await _calibration_rows(tle, start, end)
            if _on(region_photo_tab):
                rows = await run.io_bound(
                    plan_ops.region_photo_rows,
                    tle,
                    start,
                    end,
                    regions=tuple(photo_regions.value or ()),
                    hemispheres=tuple(photo_hemispheres.value or ()),
                    every_sec=float(photo_every.value or 60),
                    night_sun_elevation_deg=float(night_sun.value or 0),
                    setup_lead_sec=float(photo_setup_lead.value or 0),
                    daily_folders=photo_folder.value == "day",
                    capture_blob=photo_blob.value,
                    camera_setup=bool(photo_setup.value),
                    rpy_deg=_photo_rpy(),
                    roll_sweep=photo_pointing.value == "sweep",
                )
            else:
                if places_error.text:  # Not just the good lines.
                    raise ValueError(places_error.text.splitlines()[0])
                problems: list[str] = []
                details: list[dict[str, Any]] = []
                rows = await run.io_bound(
                    plan_ops.place_photo_rows,
                    tle,
                    start,
                    end,
                    places=[
                        (r["lat"], r["lon"], r["height"], r["look"])
                        for r in place_table.rows
                    ],
                    mode_lead_sec=float(place_mode_lead.value or 0),
                    setup_lead_sec=float(place_setup_lead.value or 0),
                    daily_folders=place_folder.value == "day",
                    capture_blob=place_blob.value,
                    camera_setup=bool(place_setup.value),
                    problems=problems,
                    details=details,
                )
                # One per planned place, in order. Each command ends
                # ";<mode>)": show auto's, then override it.
                captures = iter(
                    r
                    for r in rows or []
                    if r["telecommand"].startswith(mpi_ops.CAMERA_CAPTURE_PREFIXES)
                )
                changed = False
                for problem, d, p in zip(
                    problems, details, place_table.rows, strict=True
                ):
                    near, sun = d["closest"], d.get("satellite_sun")
                    # The rest still fill in when one place can't be planned.
                    c = None if problem else next(captures)
                    # As _place_photo_rows' notes put it.
                    got = re.search(r"(-?\d+)° off-nadir", c["notes"]) if c else None
                    shown = {
                        "auto": c["telecommand"][-2] if c else "?",
                        "at": c["tsexec_start"]
                        if c
                        else problem.split("): ", 1)[-1].split(": closest approach")[0],
                        "off_nadir": f"≈{got[1]}" if got else "",
                        # Also when it can't be planned: explains why.
                        "closest": plan_ops.format_time(near[0]) if near else "",
                        "closest_off_nadir": f"{near[1]:.0f}" if near else "",
                        "sun_at_place": f"{d['sun_at_place_deg']:.0f}" if c else "",
                        "satellite_sun": ""
                        if sun is None
                        else "sun"
                        if sun >= 1
                        else "umbra"
                        if sun <= 0
                        else f"penumbra ({sun:.0%} sun)",
                    }
                    changed |= any(p[k] != v for k, v in shown.items())
                    p.update(shown)
                    if c and p["brightness"] != "auto":
                        c["telecommand"] = f"{c['telecommand'][:-2]}{p['brightness']})"
                if changed:  # Else leave be: a refresh closes an open edit.
                    place_table.update()
                if bad := next((x for x in problems if x), None):
                    raise ValueError(bad)  # Populate all or nothing, as before.
            return rows or []

        def _summary(rows: list[dict[str, Any]]) -> str:  # noqa: PLR0911 -- one per tab
            """What Populate added, as a line of the pass's Summary, marked
            auto-generated and by which tab ("" if nothing to say: SatNOGS
            windows only fill in times)."""
            if _on(recipe_tab):
                r = recipes.get(recipe.value or "")
                return f"🪄 Recipe: {r['name']}" if r else ""
            if _on(downlink_tab):
                path, offset, length = (chunk.value or ";0;0").rsplit(";", 2)
                return (
                    f"🪄 Downlink chunk: {path} bytes {int(offset):,} + {int(length):,}"
                )
            if _on(list_dirs_tab):
                return f"🪄 List directories: {plural(len(rows), 'listing')}"
            if _on(delete_tab):
                return f"🪄 Delete downlinked files: {plural(len(rows), 'file')}"
            if _on(all_tab):
                files_ = len({r["telecommand"] for r in rows})
                where = f" in {all_paths.value}" if all_paths.value else ""
                return f"🪄 Downlink {plural(files_, 'missing file chunk')}{where}"
            if _on(windows_tab):
                return ""  # Its rows have no telecommand yet.
            pics = sum(
                r["telecommand"].startswith(mpi_ops.CAMERA_CAPTURE_PREFIXES)
                for r in rows
            )
            if _on(region_photo_tab):
                rpy = _photo_rpy()
                how = (
                    f"at {rpy}" if rpy else photo_pointing.options[photo_pointing.value]
                )
                return f"🪄 Aurora/STEVE, {how}: {plural(pics, 'photo')}"
            if _on(calib_photo_tab):
                return (
                    f"🪄 Calibration photos at {_calib_rpy()}: {plural(pics, 'photo')}"
                )
            if _on(place_photo_tab):
                return "🪄 Photo of a place: " + "; ".join(
                    f"{r['lat']:.2f}°, {r['lon']:.2f}°" for r in place_table.rows
                )
            return ""

        async def _count() -> None:
            nonlocal generation
            generation += 1
            mine = generation
            await asyncio.sleep(0.3)  # Wait out a burst of keystrokes.
            if mine != generation:
                return
            count.text = "Counting rows..."
            count_spinner.set_visibility(True)
            if _on(all_tab):
                _show_all_files()
            try:
                rows = await _build()
                text = f"Populate will add {plural(len(rows), 'row')}"
                if (
                    _on(region_photo_tab)
                    or _on(place_photo_tab)
                    or _on(calib_photo_tab)
                ):
                    pics = sum(
                        r["telecommand"].startswith(mpi_ops.CAMERA_CAPTURE_PREFIXES)
                        for r in rows
                    )
                    text += f", taking {plural(pics, 'photo')}"
                if (_on(downlink_tab) or _on(all_tab)) and rows:
                    # Interval rows with absolute times: any AOS not after them
                    # gives the same count.
                    try:
                        n = (
                            plan_ops.agenda_tcmd_counts(
                                [plan_ops.FIELD_DEFAULTS | r for r in rows],
                                min(
                                    plan_ops.parse_stored_time(r["tsexec_start"])
                                    for r in rows
                                ),
                            ).exec
                            - 1
                        )  # Not the agenda's own first command.
                        text += f", {plural(n, 'telecommand')} to execute"
                    except ValueError:
                        text += " (the agenda has an error)"
                text += "."
                if _on(region_photo_tab):
                    text += f"\n{plan_ops.region_photo_moon_note(rows)}"
                if _on(all_tab) and mine == generation:
                    _show_all_files(rows)
                    table = plan_ops.downlink_file_table(rows, _all_targets())
                    sent = sum(f["planned"] > 0 for f in table)
                    whole = sum(f["planned"] == f["chunks"] for f in table)
                    text += (
                        f" Downlinks {sent} of {plural(len(table), 'ticked file')}"
                        + (f" ({sent - whole} only partly)" if sent > whole else "")
                        + "."
                    )
            except Exception as exc:  # noqa: BLE001 -- show any failure to the operator
                text = f"Can't populate: {exc}"
            if mine == generation:
                count.text = text
                count_spinner.set_visibility(False)

        async def _populate() -> None:
            if (user := who()) is None:
                return
            # The photo planners take seconds: show it's working (and block a
            # second click adding everything twice).
            populate.props("loading")
            try:
                rows = await _build()  # Afresh: the count shown may be stale.
            except Exception as exc:  # noqa: BLE001 -- show any failure to the operator
                ui.notify(f"Couldn't populate: {exc}", type="negative", multi_line=True)
                return
            finally:
                populate.props(remove="loading")
            if not rows:
                ui.notify("Nothing to add.", type="warning")
                return
            if who() is None:  # Again: the build takes seconds.
                return
            try:
                store.add([r | {"uplink_aos": uplink_aos} for r in rows], user)
            except plan_ops.PlanLockedError as exc:
                ui.notify(str(exc), type="negative", multi_line=True)
                return
            if uplink_aos and (summary := _summary(rows)):
                notes = store.list_pass_notes().get(uplink_aos, {})
                old = notes.get("summary", "").rstrip()
                if summary not in old.splitlines():
                    store.set_pass_note(
                        uplink_aos,
                        "summary",
                        f"{old}\n{summary}" if old else summary,
                        user,
                    )
            ui.notify(f"Added {plural(len(rows), 'row')}.", type="positive")
            dialog.delete()

        def _refresh_windows() -> None:
            """The windows in From/To, all ticked (like the interval tool's
            table: stations, start, end, duration)."""
            try:
                a, b = _time_range(range_from.value or "", range_to.value or "")
                windows_table.rows = plan_ops.satnogs_window_table(data_dir, a, b)
            except (ValueError, LookupError) as exc:
                windows_info.text = str(exc)
                windows_table.rows = []
            else:
                total = sum(
                    (
                        plan_ops.parse_stored_time(r["end"])
                        - plan_ops.parse_stored_time(r["start"])
                        for r in windows_table.rows
                    ),
                    timedelta(),
                )
                windows_info.text = (
                    f"{plural(len(windows_table.rows), 'window')}, "
                    f"{duration_str(total)} in all."
                )
            windows_table.selected = list(windows_table.rows)
            windows_table.update()

        _refresh_chunks()
        _refresh_recipes()
        _refresh_windows()
        try:
            dir_entries = plan_ops.load_directory_entries(data_dir)
        except LookupError as exc:
            dir_entries = {}
            dirs_info.text = str(exc)

        def _refresh_dirs() -> None:
            """A row per folder, its listings for the page size; ticks kept."""
            page = max(int(list_page.value or 0), 1)
            ticked = {r["path"] for r in dirs_table.selected}
            dirs_table.rows = [
                {
                    "path": d or "/",
                    "entries": n,
                    "listings": len(range(0, n + page, page)),
                }
                for d, n in dir_entries.items()
            ]
            dirs_table.selected = [r for r in dirs_table.rows if r["path"] in ticked]
            dirs_table.update()

        deletable = plan_ops.load_deletable_files(data_dir, commands)

        def _refresh_deletable() -> None:
            """A row per deletable file under the filter, all ticked: a file
            shown again by a filter change is ticked again too."""
            delete_table.rows = [
                {
                    "path": r["file_path"],
                    "size": f"{r['file_size']:,}" if r["file_size"] is not None else "",
                    "downlinked": plan_ops.format_time(r["last_downlinked_at"])
                    if r["last_downlinked_at"]
                    else "",
                }
                for r in deletable.iter_rows(named=True)
                if (delete_paths.value or "") in r["file_path"]
            ]
            delete_table.selected = list(delete_table.rows)
            delete_table.update()

        _refresh_deletable()
        delete_paths.on_value_change(_refresh_deletable)
        delete_paths.on_value_change(_count)
        delete_table.on_select(_count)
        for table in (windows_table, all_table, dirs_table, delete_table):
            _shift_selects_range(table)
        all_table.on_select(_on_all_ticked)
        all_table.on_select(_count)
        _refresh_dirs()
        dirs_table.selected = list(dirs_table.rows)  # All ticked at first.
        dirs_table.update()
        list_page.on_value_change(_refresh_dirs)
        dirs_table.on_select(_count)
        range_from.on_value_change(_refresh_windows)
        range_to.on_value_change(_refresh_windows)
        windows_table.on_select(_count)
        chunk_bytes.on_value_change(_refresh_chunks)
        for element in (
            panels,
            recipe,
            shift,
            range_from,
            range_to,
            chunk_bytes,
            chunk,
            chunk_overhead,
            all_paths,
            all_seen,
            all_week,
            all_agenda,
            all_chunk_bytes,
            all_overhead,
            min_image_bytes,
            min_chance,
            gap_sec,
            max_repeats,
            photo_pointing,
            *photo_rpy,
            photo_regions,
            photo_hemispheres,
            photo_every,
            photo_setup_lead,
            night_sun,
            photo_folder,
            photo_blob,
            photo_setup,
            place_mode_lead,
            place_setup_lead,
            place_folder,
            place_blob,
            place_setup,
            calib_places,
            calib_coast,
            calib_passes,
            calib_max_lat,
            *calib_rpy,
            calib_photos,
            calib_every,
            calib_settle,
            calib_setup_lead,
            calib_day,
            calib_folder,
            calib_blob,
            calib_setup,
            list_page,
        ):
            element.on_value_change(_count)

        def _calib_preset() -> None:
            if calib_attitude.value in plan_ops.CALIBRATION_ATTITUDES:
                rpy, *_ = plan_ops.CALIBRATION_ATTITUDES[calib_attitude.value]
                for field, angle in zip(calib_rpy, rpy, strict=True):
                    field.value = angle
            _calib_purpose()

        def _calib_angles() -> None:
            """Angles typed in: the preset they match, if any."""
            calib_attitude.value = next(
                (
                    k
                    for k, (rpy, *_) in plan_ops.CALIBRATION_ATTITUDES.items()
                    if rpy == _calib_rpy()
                ),
                None,
            )
            _calib_purpose()

        def _calib_purpose() -> None:
            preset = plan_ops.CALIBRATION_ATTITUDES.get(calib_attitude.value or "")
            calib_purpose.text = (
                f"Measures {preset[2]}" if preset else "Custom attitude"
            ) + ("; yaw's sign is unverified" if _calib_rpy()[2] else "")

        def _calib_total() -> None:
            photos = int(calib_photos.value or 0)
            if _is_coast(calib_coast.value):
                n, what = int(calib_passes.value or 0), "spot"
            else:
                n = len(plan_ops.parse_places(calib_places.value or "", []))
                what = "place"
            calib_total.text = (
                f"{plural(n, what)} \u00d7 {plural(photos, 'photo')} = "
                f"{plural(n * photos, 'photo')}"
            )

        for field in (calib_coast, calib_passes, calib_places, calib_photos):
            field.on_value_change(_calib_total)
        _calib_total()
        calib_attitude.on_value_change(_calib_preset)
        for field in calib_rpy:
            field.on_value_change(_calib_angles)
        _calib_purpose()

        picks: dict[tuple[float, float, float], dict[str, Any]] = {}
        """Look angle and brightness set per place, kept as the text's edited."""

        def _parse_places() -> None:
            problems: list[str] = []  # Bad lines: the rest still fill the table.
            parsed = plan_ops.parse_places(places.value or "", problems)
            places_error.text = "\n".join(problems)
            if hidden := (places.value or "").strip().count("\n"):
                places.props(f'suffix="+{hidden} more"')
            else:
                places.props(remove="suffix")
            place_table.rows = [
                {
                    "n": n,
                    "lat": lat,
                    "lon": lon,
                    "height": height,
                    "at": "",
                    "closest": "",
                    "closest_off_nadir": "",
                    "sun_at_place": "",
                    "satellite_sun": "",
                    "off_nadir": "",
                    "auto": "?",
                    "look": 0,
                    "brightness": "auto",
                }
                | picks.get((lat, lon, height), {})
                for n, (lat, lon, height) in enumerate(parsed, 1)
            ]
            place_table.update()

        async def _edit_place(e: GenericEventArguments) -> None:
            row = place_table.rows[e.args["n"] - 1]
            v = e.args["v"]
            if e.args["field"] == "look":
                try:
                    v = min(max(float(v), -90), 90)
                except (TypeError, ValueError):
                    v = 0
            row[e.args["field"]] = v
            picks.setdefault((row["lat"], row["lon"], row["height"]), {})[
                e.args["field"]
            ] = v
            place_table.update()
            await _count()

        place_table.on("edit", _edit_place)
        _parse_places()
        places.on_value_change(_parse_places)
        places.on_value_change(_count)
        ui.timer(0, _count, once=True)

        with actions:
            ui.button("Cancel", on_click=dialog.delete).props("flat")
            populate = ui.button("Populate", on_click=_populate)
    dialog.on("hide", dialog.delete)
    dialog.open()
