"""Data layer for the web UI's Plan page: the collaborative command
plan (a SQLite file in the data dir, shared by every browser), its
name/password login, agenda generation, and the auto-populate generators.

The plan holds the same rows as the mission-ops spreadsheet
`cts1_spreadsheet_to_agenda` reads (Mode, tsexec Start/End, Interval,
Telecommand, ...), each assigned to the RAO uplink pass (by AOS) it goes up
on -- or to none yet, to be uplinked later. A pass's agenda is built by
`cts1_spreadsheet_to_agenda.build_agenda`, exactly as from a spreadsheet.

No NiceGUI here -- see `plan_ops_page`.
"""

from __future__ import annotations

__all__ = [
    "ADCS_SETTLE_SEC",
    "AGENDA_LOCK_VALUES",
    "AGENDA_SENT",
    "CALIBRATION_ATTITUDES",
    "COAST_MAX_LAT_DEG",
    "DB_FILENAME",
    "MIN_COAST_SUN_DEG",
    "PASS_NOTE_FIELDS",
    "PLAN_OPS_PATH",
    "SWEEP_COMMAND_DEG",
    "SWEEP_LEG_SEC",
    "SWEEP_PHOTOS",
    "TRAINING_DB_FILENAME",
    "USERS_FILENAME",
    "XYZ_WHEEL_MODE_COMMAND",
    "AgendaCounts",
    "PlanLockedError",
    "PlanOpsStore",
    "agenda_counts_str",
    "agenda_tcmd_counts",
    "build_pass_agenda",
    "calibration_photo_rows",
    "check_command",
    "check_login",
    "coastline_spots",
    "downlink_all_rows",
    "downlink_file_table",
    "downlink_targets",
    "file_made_times",
    "invalid_fields",
    "is_locked",
    "list_directory_rows",
    "load_directory_entries",
    "load_incomplete_files",
    "load_planned_files",
    "load_satnogs_windows",
    "load_users",
    "missing_chunk_targets",
    "note_editable",
    "parse_agenda",
    "parse_pass_url_time",
    "parse_places",
    "pass_info_rows",
    "pass_key",
    "pass_notes_comment",
    "pass_url",
    "place_photo_rows",
    "region_photo_moon_note",
    "region_photo_rows",
    "reset_training_plan",
    "satnogs_downlink_rows",
    "satnogs_window_rows",
    "table_rows",
    "telecommand_issues",
    "to_tsv",
    "to_xlsx",
    "to_xlsx_sheets",
    "training_only",
    "with_info",
]

import csv
import functools
import hmac
import io
import itertools
import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass, fields
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast

import numpy as np
import openpyxl
import polars as pl
import satkit as sk
from loguru import logger
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from cts1_mo_tools import adcs_pointing as pointing
from cts1_mo_tools import cts1_plan_mpi_ops as mpi_ops
from cts1_mo_tools import magcoords as mc
from cts1_mo_tools.cts1_processing_pipeline import orbit
from cts1_mo_tools.cts1_processing_pipeline.file_reassembly import ByteStatus
from cts1_mo_tools.cts1_processing_pipeline.source_step_2_fetch_satnogs_schedule import (  # noqa: E501
    pipeline as source_step_2_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_4_reassemble_tcmd_responses import (
    pipeline as step_4_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_7_list_satellite_files import (
    pipeline as step_7_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_8_reassemble_downlinked_files import (
    pipeline as step_8_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui import coastline
from cts1_mo_tools.cts1_processing_pipeline.web_ui.station_scores import STEP_SEC
from cts1_mo_tools.cts1_satnogs_interval import (
    CoverageWindow,
    build_coverage_windows,
    window_countries,
)
from cts1_mo_tools.cts1_spreadsheet_to_agenda import (
    FIRST_TCMD,
    build_agenda,
    build_summary_comment,
    format_command,
    parse_interval,
    substitute,
)
from cts1_mo_tools.cts1_validate_agenda import (
    TAGS,
    Issue,
    strip_comment,
    validate_telecommand,
)
from cts1_mo_tools.plural import plural
from cts1_mo_tools.time_str import duration_str

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence
    from pathlib import Path

PLAN_OPS_PATH: Final = "/plan"
"""The Plan page's URL path; `?aos=<pass_key>` opens it at that pass."""

DB_FILENAME: Final = "plan_ops.sqlite"
TRAINING_DB_FILENAME: Final = "plan_ops_training.sqlite"
"""Training mode's plan: one shared copy, never uplinked."""
USERS_FILENAME: Final = "plan_ops_users.json"

TIME_FORMAT: Final = "%Y-%m-%d %H:%M:%S"
"""How tsexec times are stored and edited: always UTC."""

# Columns a user may edit by name (they arrive from the browser), and their
# defaults -- a spreadsheet row's, as in the template.
FIELD_DEFAULTS: Final = {
    "mode": "Single",
    "tsexec_start": "",
    "tsexec_end": "",
    "interval": "",
    "telecommand": "",
    "resp_fname": "",
    "repeat": "1",
    "random": "5",
    "notes": "",
}
EDITABLE_FIELDS: Final = tuple(FIELD_DEFAULTS)

AGENDA_LOCK_VALUES: Final = (
    "In Design",
    "Locked - Pending Review",
    "Locked - Ready to Send",
    "Locked - As Sent",
    "Locked - Planned, Not Sent",
    "Locked - Pass Skipped",
)
"""The picklist for a pass's `agenda_lock` note; unset reads as the first.
Every other value locks the pass's agenda: its commands and other notes."""
AGENDA_SENT: Final = "Locked - As Sent"


def note_editable(field: str, agenda_lock: str) -> bool:
    """Whether a pass's note `field` can be changed under its `agenda_lock`:
    the lock itself always; who uplinks and approves it, while in review or
    waiting to go.
    """
    return (
        field == "agenda_lock"
        or not is_locked(agenda_lock)
        or (
            agenda_lock in {"Locked - Pending Review", "Locked - Ready to Send"}
            and field in {"uplinker", "approved_by"}
        )
    )


def is_locked(agenda_lock: str) -> bool:
    """Whether a pass's `agenda_lock` note locks its agenda."""
    return agenda_lock not in {"", AGENDA_LOCK_VALUES[0]}


class PlanLockedError(ValueError):
    """A change to a locked pass's agenda."""


PASS_NOTE_FIELDS: Final = {
    "agenda_lock": "Agenda lock",
    "planner": "Main planner",
    "uplinker": "Uplinker",
    "approved_by": "Approved by",
    "summary": "Summary",
    "notes": "Notes/Context",
}
"""Each uplink pass's notes (field -> label), editable by name from the browser."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS commands (
    id INTEGER PRIMARY KEY,
    uplink_aos TEXT,  -- the RAO pass it goes up on (TIME_FORMAT); NULL = later
    mode TEXT NOT NULL DEFAULT 'Single',
    tsexec_start TEXT NOT NULL DEFAULT '',  -- TIME_FORMAT, UTC; '' = at once
    tsexec_end TEXT NOT NULL DEFAULT '',
    interval TEXT NOT NULL DEFAULT '',  -- like "2 min" or "30 sec"
    telecommand TEXT NOT NULL DEFAULT '',
    resp_fname TEXT NOT NULL DEFAULT '',
    repeat TEXT NOT NULL DEFAULT '1',
    random TEXT NOT NULL DEFAULT '5',
    notes TEXT NOT NULL DEFAULT '',
    updated_by TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT '',
    position REAL  -- the sheet's row order, set by the user (`sort` tidies it)
);
-- Bumped by every write, so each open page can tell when to reload.
CREATE TABLE IF NOT EXISTS revision (n INTEGER NOT NULL);
INSERT INTO revision SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM revision);
-- The commands as they were before each of the last UNDO_DEPTH writes.
CREATE TABLE IF NOT EXISTS undo (
    id INTEGER PRIMARY KEY,
    user TEXT NOT NULL,  -- who wrote
    commands TEXT NOT NULL  -- JSON: every row of commands
);
-- Operators' recipes (see plan_recipes); not undoable, nor in `revision`.
CREATE TABLE IF NOT EXISTS recipes (
    name TEXT PRIMARY KEY,
    notes TEXT NOT NULL DEFAULT '',
    rows TEXT NOT NULL,  -- JSON: a list of {field: value}
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
-- Who's on each uplink pass, and notes on it; not undoable.
CREATE TABLE IF NOT EXISTS pass_notes (
    uplink_aos TEXT PRIMARY KEY,  -- as commands.uplink_aos
    agenda_lock TEXT NOT NULL DEFAULT '',  -- one of AGENDA_LOCK_VALUES; '' = first
    planner TEXT NOT NULL DEFAULT '',
    uplinker TEXT NOT NULL DEFAULT '',
    approved_by TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    updated_by TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);
"""

UNDO_DEPTH: Final = 20


def _now() -> str:
    return datetime.now(UTC).strftime(TIME_FORMAT)


def format_time(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime(TIME_FORMAT)


def pass_key(aos: datetime) -> str:
    """An uplink pass's key in the plan (`uplink_aos`): its AOS, to the minute
    down -- so a fresher TLE nudging the AOS by seconds keeps the key.
    """
    return format_time(aos.replace(second=0, microsecond=0))


_NO_SECONDS = re.compile(r"\s*\d{4}-\d{2}-\d{2} \d{1,2}:\d{2}\s*")


def fill_seconds(field: str, value: str) -> str:
    """A tsexec typed without seconds ("2026-12-10 08:36") gets ":00"."""
    if field in {"tsexec_start", "tsexec_end"} and _NO_SECONDS.fullmatch(value):
        return f"{value.strip()}:00"
    return value


# An offset's sign carries on to unsigned ones after it: "LOS + 2 min 30 s".
_OFFSETS = r"(?:\s*[+-]?\s*\d+(?:\.\d+)?\s*[a-z]*)*\s*"
_PASS_TIME = re.compile(rf"\s*(AOS|LOS)(\s*[+-]{_OFFSETS}|\s*)", re.IGNORECASE)
_OFFSET = re.compile(r"([+-]?)\s*(\d+(?:\.\d+)?)\s*([a-z]*)", re.IGNORECASE)
_UNIT_SECONDS: Final = {
    **dict.fromkeys(("s", "sec", "secs", "second", "seconds"), 1),
    **dict.fromkeys(("m", "min", "mins", "minute", "minutes"), 60),
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), 3600),
}


def resolve_pass_time(text: str, aos: datetime | None, los: datetime | None) -> str:
    """A tsexec relative to the uplink pass ("LOS + 1m", "AOS - 30 seconds",
    "LOS + 2 min 30 s") as a stored time, rounded up to a whole second (so
    "LOS" is never before LOS); any other text as it is.

    Raises:
        ValueError: With no pass to take the AOS/LOS from, or an unknown unit.
    """
    if not (m := _PASS_TIME.fullmatch(text)):
        return text
    anchor_name = m[1].upper()
    anchor = aos if anchor_name == "AOS" else los
    if anchor is None:
        msg = f"{text.strip()!r}: no predicted uplink pass to take {anchor_name} from."
        raise ValueError(msg)
    seconds = offset_seconds(m[2], text)
    return format_time(_ceil_second(anchor + timedelta(seconds=seconds)))


def offset_seconds(text: str, context: str | None = None) -> float:
    """The seconds in an offset like "2h 30m", "- 5 min", "+ 1m 30s" or ""
    (0), each part's sign carrying on to unsigned ones after it.

    Raises:
        ValueError: If it isn't one (`context` is what to say it was in).
    """
    where = repr((context if context is not None else text).strip())
    if not re.fullmatch(_OFFSETS, text, re.IGNORECASE):
        msg = f"{where} isn't an offset like + 2h 30m or - 5 min."
        raise ValueError(msg)
    seconds = 0.0
    sign = "+"
    for term_sign, number, unit in _OFFSET.findall(text):
        sign = term_sign or sign
        if unit.lower() not in _UNIT_SECONDS:
            msg = f"{where}: unknown unit {unit!r} -- use s, min or h."
            raise ValueError(msg)
        seconds += float(f"{sign}{number}") * _UNIT_SECONDS[unit.lower()]
    return seconds


def sort_key(command: dict[str, Any]) -> tuple[str, str, float]:
    """A command's place in time order: by uplink pass ("later" first), then
    tsexec Start ("at once" first); ties keep their order.
    """
    return (
        command["uplink_aos"] or "",
        command["tsexec_start"],
        command["position"] or 0,
    )


def parse_stored_time(text: str) -> datetime:
    return datetime.strptime(text.strip(), TIME_FORMAT).replace(tzinfo=UTC)


_URL_TIME_FORMAT: Final = "%Y-%m-%dT%H-%M-%SZ"
"""A pass's AOS in its Plan page link: readable, with nothing to percent-encode."""


def pass_url(key: str) -> str:
    """The Plan page's link to the pass `key` (its stored `uplink_aos`)."""
    return f"{PLAN_OPS_PATH}?aos={parse_stored_time(key):{_URL_TIME_FORMAT}}"


def parse_pass_url_time(text: str) -> datetime:
    """`pass_url`'s time, or one in `TIME_FORMAT`, as older links have."""
    try:
        return datetime.strptime(text.strip(), _URL_TIME_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return parse_stored_time(text)


class PlanOpsStore:
    """The shared command plan, in a SQLite file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA)
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(commands)")}
            if "position" not in columns:  # A plan from before rows had an order.
                conn.execute("ALTER TABLE commands ADD COLUMN position REAL")
                ids = conn.execute(
                    "SELECT id FROM commands ORDER BY uplink_aos, tsexec_start, id"
                )
                conn.executemany(
                    "UPDATE commands SET position = ? WHERE id = ?",
                    list(enumerate((i for (i,) in ids.fetchall()), 1)),
                )
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(pass_notes)")}
            if "agenda_lock" not in columns:  # A plan from before agenda locks.
                conn.execute(
                    "ALTER TABLE pass_notes ADD COLUMN agenda_lock TEXT NOT NULL "
                    "DEFAULT ''"
                )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _changing(self, user: str) -> Generator[sqlite3.Connection]:
        """A write by `user`, undoable: the commands are saved first."""
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")  # No other write between save and ours.
            before = [dict(r) for r in conn.execute("SELECT * FROM commands")]
            locked_before = _locked_agendas(conn)
            yield conn
            _check_unchanged(locked_before, _locked_agendas(conn))  # Else rolled back.
            conn.execute(
                "INSERT INTO undo (user, commands) VALUES (?, ?)",
                (user, json.dumps(before)),
            )
            conn.execute(
                "DELETE FROM undo WHERE id <= (SELECT MAX(id) FROM undo) - ?",
                (UNDO_DEPTH,),
            )
            conn.execute("UPDATE revision SET n = n + 1")

    def _write(self, sql: str, params: Iterable[Any], user: str) -> None:
        with self._changing(user) as conn:
            conn.executemany(sql, params)

    def can_undo(self, user: str) -> bool:
        """Whether the plan's last write is `user`'s (and still undoable)."""
        with closing(self._connect()) as conn:
            last = conn.execute("SELECT user FROM undo ORDER BY id DESC LIMIT 1")
            return (row := last.fetchone()) is not None and row[0] == user

    def undo(self, user: str) -> str | None:
        """Put the commands back as they were before `user`'s last write --
        unless someone else has written since. Returns why not, if it can't.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            last = conn.execute(
                "SELECT id, user, commands FROM undo ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if last is None:
                return "Nothing to undo."
            if last["user"] != user:
                return f"{last['user']} has changed the plan since -- not undoing."
            locked_before = _locked_agendas(conn)
            conn.execute("DELETE FROM commands")
            for row in json.loads(last["commands"]):
                conn.execute(
                    f"INSERT INTO commands ({', '.join(row)}) "  # noqa: S608 -- our own columns
                    f"VALUES ({', '.join('?' * len(row))})",
                    tuple(row.values()),
                )
            _check_unchanged(locked_before, _locked_agendas(conn))
            conn.execute("DELETE FROM undo WHERE id = ?", (last["id"],))
            conn.execute("UPDATE revision SET n = n + 1")
        return None

    def revision(self) -> int:
        with closing(self._connect()) as conn:
            return conn.execute("SELECT n FROM revision").fetchone()[0]

    def list_commands(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM commands ORDER BY position, id")
            return [dict(r) for r in rows]

    def list_recipes(self) -> list[dict[str, Any]]:
        """The saved recipes, by name: each `{name, notes, rows, updated_by,
        updated_at}`.
        """
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM recipes ORDER BY name COLLATE NOCASE")
            return [dict(r) | {"rows": json.loads(r["rows"])} for r in rows]

    def save_recipe(
        self, name: str, notes: str, rows: list[dict[str, str]], user: str
    ) -> None:
        """Save (or replace) the recipe called `name`."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO recipes VALUES (?, ?, ?, ?, ?)",
                (name, notes, json.dumps(rows), user, _now()),
            )

    def delete_recipe(self, name: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM recipes WHERE name = ?", (name,))

    def sort(self, ids: list[int], user: str) -> None:
        """Put the `ids` commands in `sort_key` order, in the rows they hold
        between them; then renumber every row's position 1, 2, ...
        """
        commands = self.list_commands()
        chosen = set(ids)
        slots = [y for y, c in enumerate(commands) if c["id"] in chosen]
        ordered = sorted((commands[y] for y in slots), key=sort_key)
        for y, c in zip(slots, ordered, strict=True):
            commands[y] = c
        self._write(
            "UPDATE commands SET position = ? WHERE id = ?",
            ((n, c["id"]) for n, c in enumerate(commands, 1)),
            user,
        )

    def add(self, rows: list[dict[str, Any]], user: str) -> None:
        """Add `rows`, each at its `position` if it has one, else at the end."""
        now = _now()
        self._write(
            "INSERT INTO commands (position, uplink_aos, "  # noqa: S608
            f"{', '.join(EDITABLE_FIELDS)}, updated_by, updated_at) VALUES ("
            "COALESCE(?, (SELECT COALESCE(MAX(position), 0) + 1 FROM commands)), "
            f"{', '.join('?' * 12)})",
            (
                (
                    row.get("position"),
                    row.get("uplink_aos"),
                    *(
                        fill_seconds(f, str(row.get(f, d)))
                        for f, d in FIELD_DEFAULTS.items()
                    ),
                    user,
                    now,
                )
                for row in rows
            ),
            user,
        )

    def update_fields(self, changes: list[tuple[int, str, str]], user: str) -> None:
        """Set each `(command_id, field, value)`, in one write (e.g. a paste)."""
        # The field names come from the browser.
        if bad := {field for _, field, _ in changes} - set(EDITABLE_FIELDS):
            msg = f"Not editable field(s): {sorted(bad)!r}"
            raise ValueError(msg)
        now = _now()
        with self._changing(user) as conn:
            for command_id, field, value in changes:
                conn.execute(
                    f"UPDATE commands SET {field} = ?, updated_by = ?, "  # noqa: S608
                    "updated_at = ? WHERE id = ?",
                    (fill_seconds(field, value), user, now, command_id),
                )

    def move(self, ids: list[int], uplink_aos: str | None, user: str) -> None:
        now = _now()
        self._write(
            "UPDATE commands SET uplink_aos = ?, updated_by = ?, updated_at = ? "
            "WHERE id = ?",
            ((uplink_aos, user, now, i) for i in ids),
            user,
        )

    def delete(self, ids: list[int], user: str) -> None:
        self._write("DELETE FROM commands WHERE id = ?", ((i,) for i in ids), user)

    def clear_pass(self, uplink_aos: str, user: str) -> None:
        """Delete the pass's commands and notes. Undo brings back only the
        commands.

        Raises:
            PlanLockedError: If its agenda is locked.
        """
        with self._changing(user) as conn:
            conn.execute("DELETE FROM commands WHERE uplink_aos = ?", (uplink_aos,))
            conn.execute("DELETE FROM pass_notes WHERE uplink_aos = ?", (uplink_aos,))

    def list_pass_notes(self) -> dict[str, dict[str, str]]:
        """Each uplink pass's notes, by its `uplink_aos`."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM pass_notes")
            return {r["uplink_aos"]: dict(r) for r in rows}

    def set_pass_note(self, uplink_aos: str, field: str, value: str, user: str) -> None:
        """Set one of a pass's `PASS_NOTE_FIELDS`."""
        if field not in PASS_NOTE_FIELDS:  # The field name comes from the browser.
            msg = f"Not a pass note field: {field!r}"
            raise ValueError(msg)
        if field == "agenda_lock" and value not in AGENDA_LOCK_VALUES:
            msg = f"Not an agenda lock value: {value!r}"
            raise ValueError(msg)
        with closing(self._connect()) as conn, conn:
            lock = conn.execute(
                "SELECT agenda_lock FROM pass_notes WHERE uplink_aos = ?", (uplink_aos,)
            ).fetchone()
            if lock and not note_editable(field, lock[0]):
                raise PlanLockedError(_locked_message(uplink_aos, lock[0]))
            conn.execute(
                f"INSERT INTO pass_notes (uplink_aos, {field}, updated_by, "  # noqa: S608
                "updated_at) VALUES (?, ?, ?, ?) ON CONFLICT (uplink_aos) DO UPDATE "
                f"SET {field} = excluded.{field}, updated_by = excluded.updated_by, "
                "updated_at = excluded.updated_at",
                (uplink_aos, value, user, _now()),
            )
            conn.execute("UPDATE revision SET n = n + 1")  # Open pages reload.


def _locked_message(uplink_aos: str, agenda_lock: str) -> str:
    return (
        f'The {uplink_aos[:16]}Z pass\'s agenda is "{agenda_lock}". Set its '
        f'Agenda lock back to "{AGENDA_LOCK_VALUES[0]}" to change it.'
    )


def _locked_agendas(
    conn: sqlite3.Connection,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Each locked pass's commands, in order (positions left out: renumbering
    them, as `sort` does, keeps the agenda), by `(uplink_aos, agenda_lock)`."""
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for aos, lock in conn.execute("SELECT uplink_aos, agenda_lock FROM pass_notes"):
        if is_locked(lock):
            rows = conn.execute(
                "SELECT * FROM commands WHERE uplink_aos = ? ORDER BY position, id",
                (aos,),
            )
            out[aos, lock] = [
                {k: r[k] for k in r.keys() if k != "position"}  # noqa: SIM118 -- Row
                for r in rows
            ]
    return out


def _check_unchanged(
    before: dict[tuple[str, str], list[dict[str, Any]]],
    after: dict[tuple[str, str], list[dict[str, Any]]],
) -> None:
    for (aos, lock), rows in before.items():
        if after.get((aos, lock)) != rows:  # Missing: its lock was removed.
            raise PlanLockedError(_locked_message(aos, lock))


# ---------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------


def _read_users(path: Path) -> dict[str, tuple[str, bool]]:
    """`{name: (password, training only)}` from the JSON file, whose values
    are each a password or `{"password": ..., "training": true}`.
    """
    if not path.exists():
        return {}
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    msg = (
        f'{path} must be a JSON object of "name": "password" pairs (or '
        '"name": {"password": "...", "training": true} for a trainee).'
    )
    if not isinstance(raw, dict):
        raise ValueError(msg)  # noqa: TRY004 -- a bad file, not a bad argument
    users: dict[str, tuple[str, bool]] = {}
    for name, value in cast("dict[Any, Any]", raw).items():
        if isinstance(value, str):
            value = {"password": value}  # noqa: PLW2901
        if not isinstance(value, dict):
            raise ValueError(msg)  # noqa: TRY004
        entry = cast("dict[str, Any]", value)
        password, training = entry.get("password"), entry.get("training", False)
        if not (
            isinstance(name, str)
            and isinstance(password, str)
            and password
            and isinstance(training, bool)
        ):
            raise ValueError(msg)
        users[name] = (password, training)
    return users


def load_users(path: Path) -> dict[str, str]:
    """`{name: password}` from the users JSON file; empty if there's none."""
    return {name: password for name, (password, _) in _read_users(path).items()}


def training_only(path: Path, name: str) -> bool:
    """Whether `name` may only use training mode."""
    return _read_users(path).get(name, ("", False))[1]


def reset_training_plan(live: Path, training: Path) -> None:
    """Make the training plan a copy of the live one (without its undo
    history), at a new revision so open training pages reload.
    """
    old_revision = PlanOpsStore(training).revision() if training.exists() else 0
    PlanOpsStore(live)  # Make sure it exists, with today's schema.
    with (
        closing(sqlite3.connect(live)) as src,
        closing(sqlite3.connect(training)) as dst,
    ):
        src.backup(dst)
        with dst:
            dst.execute("DELETE FROM undo")
            dst.execute("UPDATE revision SET n = MAX(n, ?) + 1", (old_revision,))


def check_login(path: Path, name: str, password: str) -> bool:
    expected = load_users(path).get(name)
    return expected is not None and hmac.compare_digest(
        expected.encode(), password.encode()
    )


# ---------------------------------------------------------------------
# Agenda
# ---------------------------------------------------------------------


def _sheet_time(text: str, pass_start: datetime, label: str) -> str:
    """A stored tsexec as `cts1_spreadsheet_to_agenda` takes it: a full date
    and time (so any number of days on) after the pass start, or "0" for "at
    once".
    """
    if not text.strip() or text.strip() in {"0", "past"}:
        return "0"
    dt = parse_stored_time(text)
    if dt < pass_start:
        msg = f"{label} {text} is before the uplink pass's AOS."
        raise ValueError(msg)
    return format_time(dt)


def _invalid_times(
    command: dict[str, str], uplink_los: datetime | None
) -> dict[str, str]:
    """`invalid_fields`' for the tsexec Start and End of `command` (stripped)."""
    interval = command["mode"].lower() == "interval"
    bad: dict[str, str] = {}
    times: dict[str, datetime] = {}
    for field in ("tsexec_start", "tsexec_end") if interval else ("tsexec_start",):
        label = field.removeprefix("tsexec_")
        if command[field] in {"", "0", "past"}:
            if interval:
                bad[field] = f"Interval needs a tsexec {label}"
            continue
        try:
            times[field] = parse_stored_time(command[field])
        except ValueError:
            bad[field] = f"unreadable tsexec {label}"
    start, end = times.get("tsexec_start"), times.get("tsexec_end")
    if start and uplink_los and start < uplink_los:
        bad["tsexec_start"] = f"runs before LOS ({uplink_los:%H:%M:%S}Z)"
    if start and end and end < start:
        bad["tsexec_end"] = "tsexec end is before its start"
    return bad


def invalid_fields(
    command: dict[str, Any], uplink_los: datetime | None
) -> dict[str, str]:
    """Each field of `command` its agenda can't be built with (or that would
    run before its uplink pass's LOS, so before it's even been uplinked) ->
    why; {} if none. A blank or "0" tsexec Start (run at once) is deliberate
    on a Single command.
    """
    command = {f: str(command.get(f) or "").strip() for f in FIELD_DEFAULTS}
    mode = command["mode"].lower()
    bad: dict[str, str] = {}
    if mode not in {"single", "interval"}:
        bad["mode"] = "Mode isn't Single or Interval"
    if not command["telecommand"]:
        bad["telecommand"] = "no telecommand"
    bad = _invalid_telecommand(command) | bad
    bad |= _invalid_times(command, uplink_los)
    if mode == "interval":
        try:
            step = parse_interval(command["interval"])
        except ValueError:
            step = None
        if not step or step <= timedelta(0):  # 0 would never end.
            bad["interval"] = "Interval isn't like 30 sec or 5 min"
    if mode == "single":
        for field in ("repeat", "random"):
            if not command[field].isdigit():
                bad[field] = f"{field.capitalize()} isn't a whole number"
    return bad


def telecommand_issues(command: dict[str, Any]) -> list[Issue]:
    """What `cts1_validate_agenda` finds wrong with `command`'s agenda line
    (with stand-in times; [] without a telecommand)."""
    telecommand = str(command.get("telecommand") or "").strip()
    if not telecommand:
        return []
    start = str(command.get("tsexec_start") or "").strip()
    has_tsexec = str(command.get("mode")).lower() == "interval" or start not in {
        "",
        "0",
    }
    # Any 13-digit Unix ms time stands in, so the line is as long as it'll be.
    when = datetime(2030, 1, 1, tzinfo=UTC)
    resp_fname = substitute(str(command.get("resp_fname") or "").strip(), when)
    line = format_command(
        substitute(telecommand, when), when, when if has_tsexec else None, resp_fname
    )
    return validate_telecommand(line)


def _invalid_telecommand(command: dict[str, Any]) -> dict[str, str]:
    """`telecommand_issues`' errors, by field (first error each)."""
    bad: dict[str, str] = {}
    for issue in telecommand_issues(command):
        field = "resp_fname" if "@resp_fname" in issue.message else "telecommand"
        if issue.severity == "error":
            bad.setdefault(field, issue.message)
    return bad


def check_command(
    command: dict[str, Any],
    uplink_los: datetime | None,
    made_at: dict[str, datetime] | None = None,
) -> str:
    """`invalid_fields`' reasons, the telecommand's warnings, and (by
    `made_at`, as `file_made_times` gives them) a bulk downlink of a file
    before it's made, as one warning; "" if none."""
    reasons = [
        *invalid_fields(command, uplink_los).values(),
        *(i.message for i in telecommand_issues(command) if i.severity == "warning"),
    ]
    if early := _downlinked_before_made(command, made_at or {}):
        reasons.append(early)
    return "; ".join(f"⚠ {r}" for r in reasons)


def _run_time(command: dict[str, Any]) -> datetime | None:
    """When `command` first runs: its tsexec start, else ("" or "0": at once)
    its uplink; None if unknown or mistyped."""
    start = str(command.get("tsexec_start") or "").strip()
    at = start if start not in {"", "0"} else str(command.get("uplink_aos") or "")
    try:
        return parse_stored_time(at) if at.strip() else None
    except ValueError:
        return None


def _downlinked_before_made(
    command: dict[str, Any], made_at: dict[str, datetime]
) -> str:
    """Why `command` bulk-downlinks a file before it's made; "" if it doesn't."""
    prefix = BULK_DOWNLINK_COMMAND.split("{", 1)[0]
    telecommand = str(command.get("telecommand") or "").strip()
    if not telecommand.startswith(prefix) or (at := _run_time(command)) is None:
        return ""
    name = telecommand.removeprefix(prefix).rstrip(")").split(";", 1)[0]
    path = step_7_pipeline.normalize_path(name)
    made = made_at.get(path) if path else None
    if made is None or at >= made:
        return ""
    return f"downlinks {path} before it's made ({format_time(made)}Z)"


def pass_info_rows(
    notes: dict[str, str],
    aos: datetime,
    los: datetime | None,
    max_elevation_deg: float | None,
) -> list[list[str]]:
    """An uplink pass's times and notes (`PASS_NOTE_FIELDS`), as [label,
    value] rows."""
    rows = [
        ["Uplink pass AOS", f"{format_time(aos)}Z"],
        ["Uplink pass LOS", f"{format_time(los)}Z" if los else "?"],
        [
            "Max elevation",
            f"{max_elevation_deg:.1f}°" if max_elevation_deg is not None else "?",
        ],
    ]
    for field, label in PASS_NOTE_FIELDS.items():
        value = notes.get(field, "").strip() or (
            AGENDA_LOCK_VALUES[0] if field == "agenda_lock" else "-"
        )
        rows.append([label, value])
    return rows


def pass_notes_comment(
    notes: dict[str, str],
    aos: datetime,
    los: datetime | None,
    max_elevation_deg: float | None,
) -> str:
    """`pass_info_rows` as "#" comment lines to head its agenda; multi-line
    notes indented under their label.
    """
    lines: list[str] = []
    for label, value in pass_info_rows(notes, aos, los, max_elevation_deg):
        if "\n" in value:
            lines += [f"{label}:", *(f"    {line}" for line in value.splitlines())]
        else:
            lines.append(f"{label}: {value}")
    return "".join(f"# {line}".rstrip() + "\n" for line in lines) + "\n"


def build_pass_agenda(commands: list[dict[str, Any]], pass_aos: datetime) -> str:
    """The agenda file text for one pass's commands, as
    `cts1_spreadsheet_to_agenda` would write it from the same spreadsheet.

    Raises:
        ValueError: On a command the agenda can't be built with.
    """
    rows = _agenda_rows(commands, pass_aos)
    if not rows:
        return ""
    agenda = build_agenda(pass_aos, rows)
    return build_summary_comment(rows) + "\n\n" + "\n".join(agenda) + "\n"


# Strict about tags: a mistyped @tsexec= mustn't import as "run at once".
_AGENDA_LINE = re.compile(
    rf"((?:CTS1|SSO)\+\w+\([^)!]*\))((?:@(?:{'|'.join(TAGS)})=[^@!]*)*)!"
)


def parse_agenda(text: str) -> list[dict[str, str]]:
    """An agenda file's commands (made by any tool) as Single rows, in time
    order. Copies of a line (same `@tssent`, so it runs once) are one row,
    sent as many times; the `@tssent`s and the first command that
    `build_agenda` adds are left out, as the export makes its own.

    Raises:
        ValueError: If any line can't be read, naming each.
    """
    rows: dict[tuple[str, int], tuple[int, dict[str, str]]] = {}
    copies: Counter[tuple[str, int]] = Counter()
    bad: list[str] = []
    for n, raw in enumerate(text.splitlines(), 1):
        if not (line := strip_comment(raw)):
            continue
        if not (m := _AGENDA_LINE.fullmatch(line)):
            bad.append(f"Line {n}: not a telecommand: {line[:80]}")
            continue
        # Reversed: the satellite uses the first of a repeated tag.
        tags = dict(t.split("=", 1) for t in reversed(m[2].split("@")[1:]))
        if f"{m[1]}!" == FIRST_TCMD and "tsexec" not in tags:
            continue
        try:
            tssent = int(tags.get("tssent", "0"))
            tsexec = int(tags.get("tsexec", "0"))
            start = (
                format_time(datetime.fromtimestamp(tsexec / 1000, UTC))
                if tsexec
                else "0"
            )
        except (ValueError, OverflowError, OSError):
            bad.append(f"Line {n}: unreadable @tssent or @tsexec: {line[:80]}")
            continue
        key = (line, 0 if tssent else n)  # With no tssent, each copy runs.
        copies[key] += 1
        rows[key] = (
            tssent,
            FIELD_DEFAULTS
            | {
                "tsexec_start": start,
                "telecommand": m[1],
                "resp_fname": tags.get("resp_fname", ""),
                "random": str(copies[key] - 1),
            },
        )
    if bad:
        more = [f"... and {len(bad) - 5} more"] if len(bad) > 5 else []  # noqa: PLR2004
        raise ValueError("\n".join(bad[:5] + more))
    ordered = sorted(rows.values(), key=lambda r: (r[1]["tsexec_start"], r[0]))
    return [row for _, row in ordered]


class AgendaCounts(NamedTuple):
    """The telecommands in a pass's agenda (see `agenda_tcmd_counts`)."""

    actions: int
    """Distinct telecommands, whenever run: 20 downlinks of one file at
    different times are one action."""
    exec: int
    """Executions: distinct agenda lines, each telecommand at each time it's run."""
    uplink: int
    """Every line uplinked, with Repeat, Random and the first command's
    copies."""


def agenda_tcmd_counts(
    commands: list[dict[str, Any]], pass_aos: datetime
) -> AgendaCounts:
    """The telecommands in `commands`' agenda for the pass at `pass_aos`
    (all 0 for none).

    Raises:
        ValueError: If the agenda can't be built.
    """
    if not commands:
        return AgendaCounts(0, 0, 0)
    # shortcut: silences its "tsexec in the past" warnings process-wide while
    # this builds, so a concurrent download may lose its (logged-only) ones.
    logger.disable(_AGENDA_LOGGER)
    try:
        lines = build_agenda(pass_aos, _agenda_rows(commands, pass_aos))
    finally:
        logger.enable(_AGENDA_LOGGER)
    # A line is "<telecommand>@tssent=...[@tsexec=...][@resp_fname=...]!".
    actions = {line.split("@tssent=")[0] for line in lines}
    return AgendaCounts(len(actions), len(set(lines)), len(lines))


def agenda_counts_str(
    commands: list[dict[str, Any]], pass_aos: datetime | None, sep: str = " · "
) -> str:
    """Like "3 rows · 2 distinct actions · 4 exec TCMDs · 12 uplink TCMDs":
    the rows, then
    `agenda_tcmd_counts` for the pass at `pass_aos`. No TCMDs with no pass or
    rows; "?" if the agenda can't be built."""
    text = plural(len(commands), "row")
    if pass_aos is None or not commands:
        return text
    try:
        counts = agenda_tcmd_counts(commands, pass_aos)
    except ValueError:
        return f"{text}{sep}? TCMDs (the agenda has an error)"
    return sep.join(
        [
            text,
            plural(counts.actions, "distinct action"),
            plural(counts.exec, "exec TCMD"),
            plural(counts.uplink, "uplink TCMD"),
        ]
    )


_AGENDA_LOGGER: Final = "cts1_mo_tools.cts1_spreadsheet_to_agenda"


def _agenda_rows(
    commands: list[dict[str, Any]], pass_aos: datetime
) -> list[dict[str, str]]:
    """`commands` as `build_agenda`'s spreadsheet rows."""
    return [
        {
            "Mode": c["mode"],
            "tsexec Start (UTC)": _sheet_time(
                c["tsexec_start"], pass_aos, f"{c['telecommand']}: tsexec start"
            ),
            "tsexec End (UTC)": c["tsexec_end"]
            and _sheet_time(
                c["tsexec_end"], pass_aos, f"{c['telecommand']}: tsexec end"
            ),
            "Interval": c["interval"],
            "Telecommand": c["telecommand"],
            "resp_fname": c["resp_fname"],
            "Repeat": c["repeat"],
            "Random": c["random"],
            "TCMD Notes": c["notes"],
        }
        for c in commands
    ]


# ---------------------------------------------------------------------
# Copy/download as a spreadsheet
# ---------------------------------------------------------------------

TABLE_COLUMNS: Final = {
    "uplink": "Uplink pass",
    "mode": "Mode",
    "tsexec_start": "tsexec Start (UTC)",
    "tsexec_end": "tsexec End (UTC)",
    "interval": "Interval",
    "telecommand": "Telecommand",
    "resp_fname": "resp_fname",
    "repeat": "Repeat",
    "random": "Random",
    "notes": "TCMD Notes",
}
"""Each command's field -> its spreadsheet column header."""


def table_rows(commands: list[dict[str, Any]]) -> list[list[str]]:
    """`commands` (each with an `uplink` label) as a header row + rows."""
    return [list(TABLE_COLUMNS.values())] + [
        [str(c.get(k) or "") for k in TABLE_COLUMNS] for c in commands
    ]


def to_tsv(rows: list[list[str]]) -> str:
    """Tab-separated, quoted as Excel/Google Sheets expect on paste."""
    out = io.StringIO()
    csv.writer(out, dialect="excel-tab", lineterminator="\n").writerows(rows)
    return out.getvalue()


def with_info(rows: list[list[str]], info: list[list[str]]) -> list[list[str]]:
    """`info` (key-value rows, e.g. `pass_info_rows`), a blank row, then `rows`."""
    return [*info, [], *rows] if info else rows


def to_xlsx(rows: list[list[str]], info: list[list[str]] | None = None) -> bytes:
    """An .xlsx of `rows` (the first one a bold header), in a monospaced font,
    under `info`'s key-value rows (keys bold, values merged across the table's
    columns) and a blank row, if any."""
    return to_xlsx_sheets({"Plan": (rows, info or [])})


def to_xlsx_sheets(sheets: dict[str, tuple[list[list[str]], list[list[str]]]]) -> bytes:
    """An .xlsx with a sheet per `sheets` title, each of (rows, info) laid out
    as `to_xlsx` does."""
    workbook = openpyxl.Workbook()
    assert workbook.active is not None
    workbook.remove(workbook.active)
    for title, (rows, info) in sheets.items():
        _fill_sheet(workbook.create_sheet(title), rows, info)
    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


def _fill_sheet(sheet: Any, rows: list[list[str]], info: list[list[str]]) -> None:
    header_row = len(info) + 2 if info else 1
    for row in with_info(rows, info):
        sheet.append(row)
    for r, row in enumerate(sheet.iter_rows(), start=1):
        for c, cell in enumerate(row, start=1):
            bold = r == header_row or (r <= len(info) and c == 1)
            cell.font = Font(name="Consolas", bold=bold)
            if r <= len(info):  # Multi-line notes, on their lines.
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    widths = [
        min(max(len(v) for v in column) + 2, 100) for column in zip(*rows, strict=True)
    ]
    for i, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    # Each info value across the table's width, so long notes wrap wide.
    last = len(widths)
    for r, (_, *value) in enumerate(info, start=1):
        if last <= 2 or not value:  # noqa: PLR2004 -- key + one value column
            continue
        sheet.merge_cells(start_row=r, start_column=2, end_row=r, end_column=last)
        # Excel doesn't fit a merged cell's row height to its text: set it.
        chars = sum(widths[1:])
        lines = sum(
            max(1, math.ceil(len(line) / chars)) for line in value[0].splitlines()
        )
        if lines > 1:
            sheet.row_dimensions[r].height = 15 * lines


# ---------------------------------------------------------------------
# Auto-populate generators
# ---------------------------------------------------------------------

BULK_DOWNLINK_COMMAND: Final = (
    "CTS1+exec_blob_from_fs(blobs/bulk_downlink_start_v3.blob,0,{target})"
)
"""`target` is "<path>;<start_offset>;<length>"."""

DEFAULT_CHUNK_BYTES: Final = 30_000
"""How much a missing-chunk downlink sends, unless reconfigured."""

DOWNLINK_BYTES_PER_SEC: Final = 600
"""Bulk downlink rate, with COMMS_bulk_downlink_delay_per_packet_ms at 250
(measured: 600-650 B/s)."""

DOWNLINK_OVERHEAD_SEC: Final = 5
"""Each downlink's time on top of sending its bytes (running the command,
its response), unless reconfigured."""


def downlink_interval_sec(
    length: int, overhead_sec: int = DOWNLINK_OVERHEAD_SEC
) -> int:
    """How long a downlink of `length` bytes takes: when it can be repeated."""
    return math.ceil(length / DOWNLINK_BYTES_PER_SEC) + overhead_sec


CAMERA_SETUP_COMMAND: Final = "CTS1+camera_setup()"
CAMERA_FILENAME_FORMAT: Final = (
    "camera/%Y-%m/%Y-%m-%d_%H%M%SZ.jpg"  # As cts1_plan_mpi_ops.
)
CAMERA_DAILY_FILENAME_FORMAT: Final = "camera/%Y-%m-%d/%Y-%m-%d_%H%M%SZ.jpg"
"""The option of a new folder per UTC day, made by `_add_make_directory_rows`."""
MAKE_DIRECTORY_REPEATS: Final = 3
"""fs_make_directory before each of a folder's first this many captures, in
case one's missed."""


_INCOMPLETE_FILES_SCHEMA: Final = {
    "file_path": pl.String,
    "file_size": pl.Int64,
    "byte_length": pl.Int64,
    "missing_bytes": pl.Int64,
    "segments": pl.String,  # null if never downlinked
    "listing_status": pl.String,
    "last_downlinked_at": pl.Datetime("us", "UTC"),
}


def load_incomplete_files(data_dir: Path) -> pl.DataFrame:
    """The files not yet fully downlinked -- partly, or (if the
    satellite has told their size) not at all -- leaving out ones most
    likely deleted since, and camera .img files with a .jpg of them (that one's
    smaller); most recently downlinked first.
    """
    path = data_dir / step_8_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME
    if not path.exists():
        return pl.DataFrame(schema=_INCOMPLETE_FILES_SCHEMA)
    files = pl.read_parquet(path, columns=list(_INCOMPLETE_FILES_SCHEMA))
    kept = pl.col("listing_status").ne_missing(
        step_7_pipeline.ListingStatus.NOT_IN_LATEST_LISTING
    )
    stem = pl.col("file_path").str.replace(r"\.[^./]*$", "")
    jpg_stems = files.filter(kept, pl.col("file_path").str.ends_with(".jpg")).select(
        stem
    )["file_path"]
    return (
        # Never downlinked: all of it is missing.
        files.with_columns(
            byte_length=pl.coalesce("byte_length", "file_size"),
            missing_bytes=pl.coalesce("missing_bytes", "file_size"),
        )
        .filter(
            pl.col("missing_bytes") > 0,
            kept,
            ~(
                pl.col("file_path").str.ends_with(".img")
                & stem.is_in(jpg_stems.implode())
            ),
        )
        .sort("last_downlinked_at", descending=True, nulls_last=True)
    )


PLANNED: Final = "planned"
"""`listing_status` of a file an agenda made, that no response has mentioned."""
PLANNED_JPG_BYTES: Final = {"n": 15_000}
"""A planned camera .jpg's size guess, by its capture mode: night shots are
mostly dark, so compress small."""
PLANNED_JPG_DEFAULT_BYTES: Final = 50_000
"""Other modes' (day, twilight)."""
PLANNED_FILE_MAX_AGE: Final = timedelta(days=7)
"""Older planned files are left to listings to find."""


def load_planned_files(
    data_dir: Path, commands: Iterable[dict[str, Any]], now: datetime | None = None
) -> pl.DataFrame:
    """Files the plan's MPI recordings and camera captures (`commands`, as
    `PlanOpsStore.list_commands` gives them) make -- only those made in the
    `PLANNED_FILE_MAX_AGE` before `now`, if given -- that `downlinked_files`
    doesn't have yet; as `load_incomplete_files` gives files. A capture's .jpg is sized
    by its mode (`PLANNED_JPG_BYTES`), any other like the median known file of
    the same extension.
    """
    path = data_dir / step_8_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME
    known = (
        pl.read_parquet(path, columns=["file_path", "file_size", "byte_length"])
        if path.exists()
        else pl.DataFrame(
            schema={
                k: _INCOMPLETE_FILES_SCHEMA[k]
                for k in ("file_path", "file_size", "byte_length")
            }
        )
    )
    ext = pl.col("file_path").str.extract(r"(\.[^./]*)$")
    # shortcut: one median size per extension (an MPI file grows with its
    # recording), upgrade to bytes/s x duration if airtime estimates matter.
    sizes = dict(
        known.group_by(ext.alias("ext"))
        .agg(pl.coalesce("file_size", "byte_length").median().cast(pl.Int64))
        .iter_rows()
    )
    seen = set(known["file_path"])
    paths: dict[str, int | None] = {}  # Ordered, deduplicated: its size guess.
    for c in commands:
        name = mpi_ops.filename_arg(c["telecommand"])
        at = c["tsexec_start"] or c["uplink_aos"]  # "" = as soon as uplinked.
        if name is None or (path_ := step_7_pipeline.normalize_path(name)) is None:
            continue
        if path_ not in seen and (
            now is None
            or (at and now - PLANNED_FILE_MAX_AGE <= parse_stored_time(at) <= now)
        ):
            cmd = c["telecommand"]
            paths[path_] = (
                PLANNED_JPG_BYTES.get(cmd.rstrip(")")[-1], PLANNED_JPG_DEFAULT_BYTES)
                if path_.endswith(".jpg")
                and cmd.startswith(mpi_ops.CAMERA_CAPTURE_PREFIXES)
                else None
            )
    return pl.DataFrame(
        {"file_path": list(paths), "guess": list(paths.values())},
        schema={"file_path": pl.String, "guess": pl.Int64},
    ).select(
        "file_path",
        *(
            pl.coalesce(
                "guess", ext.replace_strict(sizes, default=None), DEFAULT_CHUNK_BYTES
            )
            .cast(pl.Int64)
            .alias(c)
            for c in ("file_size", "byte_length", "missing_bytes")
        ),
        pl.lit(None, pl.String).alias("segments"),
        pl.lit(PLANNED).alias("listing_status"),
        pl.lit(None, pl.Datetime("us", "UTC")).alias("last_downlinked_at"),
    )


CAMERA_CAPTURE_SEC: Final = 25
"""A capture's time to write its file (cts1_plan_mpi_ops' default)."""


def file_made_times(commands: Iterable[dict[str, Any]]) -> dict[str, datetime]:
    """When each file the plan's MPI recordings and camera captures
    (`commands`, as `PlanOpsStore.list_commands` gives them) make is done, by
    path: a capture `CAMERA_CAPTURE_SEC` after it runs, a recording at the next
    mpi_disable_active_mode (else when it starts). Leaves out ones run as soon
    as an unknown uplink is: they're made before anything else it uplinks runs.
    """
    timed = [
        (at, str(c["telecommand"] or "")) for c in commands if (at := _run_time(c))
    ]
    stops = sorted(
        t for t, cmd in timed if cmd.startswith("CTS1+mpi_disable_active_mode(")
    )
    made: dict[str, datetime] = {}
    for t, cmd in timed:
        name = mpi_ops.filename_arg(cmd)
        if name is None or (path := step_7_pipeline.normalize_path(name)) is None:
            continue
        done = (
            t + timedelta(seconds=CAMERA_CAPTURE_SEC)
            if cmd.startswith(mpi_ops.CAMERA_CAPTURE_PREFIXES)
            else next((s for s in stops if s >= t), t)
        )
        made[path] = max(done, made.get(path, done))  # Remade: the last one.
    return made


def downlink_ranges(
    missing: list[tuple[int, int]], file_size: int, chunk_bytes: int
) -> list[tuple[int, int]]:
    """`(start, length)` chunks of at least `chunk_bytes` (but at most the whole
    file) covering every `(start, end)` missing range -- so neighbouring small
    gaps share a chunk, and a big one goes down whole in one chunk.
    """
    if chunk_bytes <= 0:
        msg = f"Chunk size must be positive, not {chunk_bytes}."
        raise ValueError(msg)
    chunks: list[tuple[int, int]] = []
    covered = 0  # Everything before this is in a chunk already.
    for gap_start, gap_end in sorted(missing):
        gap_end = min(gap_end, file_size)  # noqa: PLW2901 -- bad data past the end.
        pos = max(gap_start, covered)
        if pos >= gap_end:
            continue
        length = min(max(chunk_bytes, gap_end - pos), file_size)
        start = max(0, min(pos, file_size - length))  # Fit inside the file.
        chunks.append((start, length))
        covered = start + length
    return chunks


def missing_chunk_targets(files: pl.DataFrame, chunk_bytes: int) -> list[str]:
    """Bulk downlink targets ("<path>;<start>;<length>") covering each
    (partly downlinked) file's missing bytes, from
    `downlinked_files` rows, in row order.
    """
    targets: list[str] = []
    for row in files.filter(pl.col("missing_bytes") > 0).iter_rows(named=True):
        missing = (
            [(0, row["byte_length"])]  # Never downlinked.
            if row["segments"] is None
            else [
                (s.start, s.end)
                for s in step_8_pipeline.decode_segments(row["segments"])
                if s.status is ByteStatus.MISSING
            ]
        )
        targets.extend(
            f"{row['file_path']};{start};{length}"
            for start, length in downlink_ranges(
                missing, row["byte_length"], chunk_bytes
            )
        )
    return targets


DEFAULT_MIN_IMAGE_BYTES: Final = 800
"""Smaller .img/.jpg files are failed captures, not worth downlinking."""


def downlink_targets(
    files: pl.DataFrame, chunk_bytes: int, min_image_bytes: int = 0
) -> list[tuple[str, int]]:
    """`(target, bytes it sends)` downlinking each of `files` (as
    `load_incomplete_files` gives them): the whole file ("<path>;0;0") if it's
    at most `chunk_bytes`, else `missing_chunk_targets`' chunks of its gaps --
    leaving out .img/.jpg files under `min_image_bytes`.
    """
    targets: list[tuple[str, int]] = []
    for row in files.iter_rows(named=True):
        size = row["file_size"] or row["byte_length"]  # The satellite's, if told.
        if size < min_image_bytes and row["file_path"].endswith((".img", ".jpg")):
            continue
        # A planned file's size is a guess: ask for all of it, whatever it is.
        if size <= chunk_bytes or row.get("listing_status") == PLANNED:
            targets.append((f"{row['file_path']};0;0", size))
        else:
            targets.extend(
                (target, int(target.rsplit(";", 1)[1]))
                for target in missing_chunk_targets(pl.DataFrame([row]), chunk_bytes)
            )
    return targets


DELETE_FILE_COMMAND: Final = "CTS1+fs_delete_file({path})"


def load_deletable_files(
    data_dir: Path, commands: Iterable[dict[str, Any]]
) -> pl.DataFrame:
    """The files that are safe to delete from the satellite: every byte
    downlinked and reassembled, and matching the satellite's SHA-256 -- but
    ones most likely deleted already, or with an fs_delete_file in the plan
    (`commands`); by path. Columns: file_path, file_size, last_downlinked_at.
    """
    path = data_dir / step_8_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME
    columns = ["file_path", "file_size", "last_downlinked_at"]
    if not path.exists():
        return pl.DataFrame(schema={k: _INCOMPLETE_FILES_SCHEMA[k] for k in columns})
    planned = {
        c["telecommand"].removeprefix("CTS1+fs_delete_file(").removesuffix(")")
        for c in commands
        if str(c["telecommand"] or "").startswith("CTS1+fs_delete_file(")
    }
    return (
        pl.read_parquet(
            path, columns=[*columns, "is_complete", "sha256_verified", "listing_status"]
        )
        .filter(
            pl.col("file_path").is_not_null(),
            pl.col("is_complete"),  # A null (unknown) drops the file too.
            pl.col("sha256_verified"),
            pl.col("listing_status").ne_missing(
                step_7_pipeline.ListingStatus.NOT_IN_LATEST_LISTING
            ),
            ~pl.col("file_path").is_in(list(planned)),
        )
        .select(columns)
        .sort("file_path")
    )


def delete_file_rows(paths: Iterable[str]) -> list[dict[str, Any]]:
    """A Single row deleting each of `paths` (as `load_deletable_files`
    gives them), run as soon as uplinked."""
    return [
        {
            "mode": "Single",
            "telecommand": DELETE_FILE_COMMAND.format(path=p),
            "notes": f"Delete {p}: downlinked whole, SHA-256 verified",
        }
        for p in paths
    ]


LIST_DIRECTORY_COMMAND: Final = "CTS1+fs_list_directory_json({path},{offset},{count})"
DEFAULT_LISTING_PAGE: Final = 25
"""Entries per listing: more can overflow the response buffer."""
LISTING_SPACING_SEC: Final = 10


def load_directory_entries(data_dir: Path) -> dict[str, int]:
    """How many entries listing each known satellite directory ("" = root)
    gives: its files (but ones most likely deleted), subdirectories, and the
    `./` and `../` entries; from `satellite_files` and the subdirectories in
    the listing responses, by path.
    """
    path = data_dir / step_7_pipeline.OUTPUT_FILENAME
    if not path.exists():
        msg = f"No satellite file list yet -- run step 7 (it writes {path.name})."
        raise LookupError(msg)
    files = pl.read_parquet(path, columns=["directory", "listing_status"]).filter(
        pl.col("listing_status").ne_missing(
            step_7_pipeline.ListingStatus.NOT_IN_LATEST_LISTING
        )
    )
    counts = dict(files.group_by("directory").len().iter_rows())
    responses_path = data_dir / step_4_pipeline.OUTPUT_FILENAME
    listed = (
        step_7_pipeline.listed_directories(
            pl.read_parquet(
                responses_path,
                columns=[
                    "first_received_at",
                    "tcmd_sent_at",
                    "is_complete",
                    "tcmd_response_text",
                ],
            )
        )
        if responses_path.exists()
        else []
    )
    dirs = {""}
    for d in [*counts, *listed]:
        while d:
            dirs.add(d)
            d = d.rpartition("/")[0]  # noqa: PLW2901 -- walk up to the root
    return {
        d: 2
        + counts.get(d, 0)
        + sum(c != "" and c.rpartition("/")[0] == d for c in dirs)
        for d in sorted(dirs)
    }


def list_directory_rows(
    entries: dict[str, int], page: int = DEFAULT_LISTING_PAGE
) -> list[dict[str, Any]]:
    """Interval rows listing each directory of `entries` (as
    `load_directory_entries` gives them) a page of `page` entries at a time,
    times left to fill in; each repeats every 10 s x the number of rows, so
    started 10 s apart they take turns. Each directory gets an extra page,
    in case up to `page` entries were added since it was last listed.
    """
    if page <= 0:
        msg = f"Entries per listing must be positive, not {page}."
        raise ValueError(msg)
    targets = [
        (directory or "/", offset, total)
        for directory, total in entries.items()
        for offset in range(0, total + page, page)  # + a spare page
    ]
    return [
        {
            "mode": "Interval",
            "interval": f"{len(targets) * LISTING_SPACING_SEC} sec",
            "telecommand": LIST_DIRECTORY_COMMAND.format(
                path=path, offset=offset, count=page
            ),
            "repeat": "",
            "random": "",
            "notes": f"List {path}: entries {offset + 1}-{offset + page} "
            f"(~{total} known)",
        }
        for path, offset, total in targets
    ]


def _read_satnogs_schedule(data_dir: Path) -> pl.DataFrame:
    """The SatNOGS schedule.

    Raises:
        LookupError: If it hasn't been fetched yet.
    """
    path = data_dir / source_step_2_pipeline.OUTPUT_FILENAME
    if not path.exists():
        msg = f"No SatNOGS schedule yet -- run source step 2 (it writes {path.name})."
        raise LookupError(msg)
    return pl.read_parquet(path)


def load_satnogs_windows(
    data_dir: Path, start: datetime, end: datetime
) -> list[tuple[datetime, datetime, str]]:
    """`(start, end, note)` of each time SatNOGS stations are scheduled to
    listen between `start` and `end`, clipped to them, from the SatNOGS
    schedule.

    Raises:
        LookupError: If the SatNOGS schedule hasn't been fetched yet.
    """
    return [
        (
            max(w.start, start),
            min(w.end, end),
            plural(w.station_count, "station"),
        )
        for w in _satnogs_coverage(data_dir, start, end)
    ]


def _satnogs_coverage(
    data_dir: Path, start: datetime, end: datetime
) -> list[CoverageWindow]:
    """The SatNOGS schedule's coverage windows overlapping `start`-`end`."""
    observations = [
        {
            "start": r["start"].isoformat(),
            "end": r["end"].isoformat(),
            "ground_station": r["ground_station_id"],
            "id": r["observation_id"],
            # Not in a schedule fetched before these were kept.
            "station_lat": r.get("station_lat"),
            "station_lng": r.get("station_lng"),
        }
        for r in _read_satnogs_schedule(data_dir).iter_rows(named=True)
    ]
    return [
        w
        for w in build_coverage_windows(observations)
        if w.end > start and w.start < end
    ]


def satnogs_window_table(
    data_dir: Path, start: datetime, end: datetime
) -> list[dict[str, Any]]:
    """`load_satnogs_windows` as table rows, as `cts1_satnogs_interval` shows
    them: stations, start, end, duration and the stations' countries.

    Raises:
        LookupError: If the SatNOGS schedule hasn't been fetched yet.
    """
    windows = _satnogs_coverage(data_dir, start, end)
    rows: list[dict[str, Any]] = []
    for w, countries in zip(windows, window_countries(windows), strict=True):
        a, b = max(w.start, start), min(w.end, end)
        rows.append(
            {
                "stations": w.station_count,
                "start": format_time(a),
                "end": format_time(b),
                "duration": duration_str(b - a),
                "countries": countries,
            }
        )
    return rows


def satnogs_window_rows(
    windows: list[tuple[datetime, datetime, str]],
) -> list[dict[str, Any]]:
    """An Interval row per SatNOGS coverage window `(start, end, note)`, with
    only its times filled in -- the telecommand is the operator's to write.
    """
    return [
        {
            "mode": "Interval",
            "tsexec_start": format_time(start),
            "tsexec_end": format_time(end),
            "repeat": "",
            "random": "",
            "notes": f"SatNOGS window ({note})",
        }
        for start, end, note in windows
    ]


def satnogs_downlink_rows(
    windows: list[tuple[datetime, datetime, str]],
    target: str,
    overhead_sec: int = DOWNLINK_OVERHEAD_SEC,
) -> list[dict[str, Any]]:
    """`satnogs_window_rows`, each downlinking `target` ("<path>;<start>;
    <length>") over and over (for SatNOGS's lossy reception), as often as
    `downlink_interval_sec` lets one downlink finish before the next.
    """
    length = int(target.rsplit(";", 1)[1])
    interval = f"{downlink_interval_sec(length, overhead_sec)} sec"
    return [
        row
        | {
            "interval": interval,
            "telecommand": BULK_DOWNLINK_COMMAND.format(target=target),
            "notes": f"Downlink {target} during {row['notes']}",
        }
        for row in satnogs_window_rows(windows)
    ]


BULK_PACKET_BYTES: Final = 195
"""Bulk-downlink data per packet."""


def _ceil_second(t: datetime) -> datetime:
    whole = t.replace(microsecond=0)
    return whole if whole == t else whole + timedelta(seconds=1)


MIN_HEARING_CHANCE: Final = 0.2
DOWNLINK_GAP_SEC: Final = 5
"""Between files, on top of the last repeat's own `DOWNLINK_OVERHEAD_SEC`."""


def downlink_all_rows(  # noqa: C901, PLR0913, PLR0915
    chance: np.ndarray,
    targets: list[tuple[str, int]],
    start: datetime,
    end: datetime,
    *,
    min_chance: float = MIN_HEARING_CHANCE,
    gap_sec: int = DOWNLINK_GAP_SEC,
    max_repeats: int = 10,
    made_at: dict[str, datetime] | None = None,
    overhead_sec: int = DOWNLINK_OVERHEAD_SEC,
) -> list[dict[str, Any]]:
    """An Interval row per bulk downlink `(target, bytes it sends)`, as
    `downlink_targets` gives them, between `start` and `end`, `gap_sec`
    apart, each only while a packet's `chance` of being heard (every `STEP_SEC`
    from `start`, as `hearing_chance` gives it) is at least `min_chance`
    throughout.

    Picks, over and over, the target, start and number of repeats (up to
    `max_repeats`) that are expected to finish the most bytes per second of
    airtime: the bytes, x the chance that every packet is heard in some repeat,
    / the time taken. Targets that never fit are left out. A target whose one
    pass outlasts every stretch of `min_chance` is started just once, where the
    most of it should be heard of what time the rest leave, and gets however far
    it gets. A target's file in `made_at` (by path, as `file_made_times` gives
    them) is only downlinked once it's made. Repeats `downlink_interval_sec`
    apart, with `overhead_sec`. In time order.
    """
    start = _ceil_second(start)
    steps = min(len(chance), int((end - start).total_seconds() // STEP_SEC))
    chance = chance[:steps]
    missed_before = np.concatenate([[0], np.cumsum(1 - chance)])
    poor_before = np.concatenate([[0], np.cumsum(chance < min_chance)])
    # Between poor steps, and the ends.
    poor_at = np.flatnonzero(np.r_[True, chance < min_chance, True])
    longest_sec = STEP_SEC * (int(np.diff(poor_at).max()) - 1)

    def steps_taken(interval: int, repeats: int) -> int:
        return math.ceil((repeats * interval + gap_sec) / STEP_SEC)

    def rates(length: int, made: int) -> np.ndarray:
        """The bytes/s expected of each number of repeats (less 1) x start."""
        interval = downlink_interval_sec(length, overhead_sec)
        width = math.ceil(interval / STEP_SEC)
        packets = math.ceil(length / BULK_PACKET_BYTES)
        table = np.zeros((max_repeats, steps))
        at = np.arange(made, steps)
        missed = np.ones(len(at))  # Of one packet, by every repeat so far.
        for i in range(max_repeats):
            a = at + i * interval // STEP_SEC
            fits = a + width <= steps
            fits[fits] = poor_before[a[fits] + width] == poor_before[a[fits]]
            at, a = at[fits], a[fits]
            missed = missed[fits] * (missed_before[a + width] - missed_before[a])
            missed /= width
            table[i, at] = (
                length * np.exp(-packets * missed) / ((i + 1) * interval + gap_sec)
            )
        # Rounded, so rounding errors don't pick between equals: the first does.
        return table.round(6)

    made_step = {
        path: max(0, math.ceil((t - start).total_seconds() / STEP_SEC))
        for path, t in (made_at or {}).items()
    }
    queue: list[tuple[str, tuple[int, int]]] = []  # The target, its table's key.
    too_long: list[tuple[str, tuple[int, int]]] = []
    for target, length in targets:
        key = (length, made_step.get(target.split(";", 1)[0], 0))
        fits = downlink_interval_sec(length, overhead_sec) <= longest_sec
        (queue if fits else too_long).append((target, key))
    tables = {key: rates(*key) for _, key in queue}
    best = {key: int(table.argmax()) for key, table in tables.items() if steps}
    free = np.ones(steps, dtype=bool)
    rows: list[dict[str, Any]] = []

    def add(target: str, length: int, at: int, repeats: int) -> None:
        interval = downlink_interval_sec(length, overhead_sec)
        first = start + timedelta(seconds=at * STEP_SEC)
        rows.append(
            {
                "mode": "Interval",
                "tsexec_start": format_time(first),
                "tsexec_end": format_time(
                    first + timedelta(seconds=(repeats - 1) * interval)
                ),
                "interval": f"{interval} sec",
                "telecommand": BULK_DOWNLINK_COMMAND.format(target=target),
                "repeat": "",
                "random": "",
            }
        )
        free[at : at + steps_taken(interval, repeats)] = False

    while queue and steps:
        target, key = max(queue, key=lambda q: tables[q[1]].flat[best[q[1]]])
        if tables[key].flat[best[key]] <= 0:
            break  # Nothing left fits.
        i, at = divmod(best[key], steps)
        add(target, key[0], at, i + 1)
        until = at + steps_taken(downlink_interval_sec(key[0], overhead_sec), i + 1)
        queue.remove((target, key))
        # No other start may run into it.
        for other in {k for _, k in queue}:
            interval = downlink_interval_sec(other[0], overhead_sec)
            for j in range(max_repeats):
                clear_from = max(0, at - steps_taken(interval, j + 1) + 1)
                tables[other][j, clear_from:until] = 0
            if tables[other].flat[best[other]] <= 0:
                best[other] = int(tables[other].argmax())
    for target, (length, made) in too_long:
        width = steps_taken(downlink_interval_sec(length, overhead_sec), 1)
        busy_before = np.concatenate([[0], np.cumsum(~free)])
        at = np.arange(made, steps - width + 1)
        at = at[
            (chance[at] >= min_chance) & (busy_before[at + width] == busy_before[at])
        ]
        if len(at):
            missed = missed_before[at + width] - missed_before[at]
            add(target, length, int(at[missed.argmin()]), 1)
    return sorted(rows, key=lambda r: r["tsexec_start"])


def downlink_file_table(
    rows: list[dict[str, Any]], targets: list[tuple[str, int]]
) -> list[dict[str, Any]]:
    """A row per file of `downlink_all_rows`' `targets`, in order, with what the
    `rows` it gave for them send: its path, the bytes and chunks (targets) to
    downlink, how many of those chunks are planned, how many downlinks that is
    with repeats, and when the first starts ("" if none).
    """
    sent = {r["telecommand"]: r for r in rows}
    files: dict[str, dict[str, Any]] = {}
    for target, length in targets:
        path = target.split(";", 1)[0]
        f = files.setdefault(
            path,
            {
                "path": path,
                "bytes": 0,
                "chunks": 0,
                "planned": 0,
                "downlinks": 0,
                "first": "",
            },
        )
        f["bytes"] += length
        f["chunks"] += 1
        if r := sent.get(BULK_DOWNLINK_COMMAND.format(target=target)):
            first, last = (
                parse_stored_time(r[k]) for k in ("tsexec_start", "tsexec_end")
            )
            interval = timedelta(seconds=int(r["interval"].removesuffix(" sec")))
            f["planned"] += 1
            f["downlinks"] += (last - first) // interval + 1
            f["first"] = min(f["first"] or r["tsexec_start"], r["tsexec_start"])
    return list(files.values())


def _camera_mode(sun_elevation_deg: float) -> str:
    """Camera mode for a target with the Sun at this elevation: day, twilight
    ("m", as for penumbra) or night."""
    if sun_elevation_deg >= 0:
        return "d"
    return "m" if sun_elevation_deg >= -6 else "n"  # noqa: PLR2004 -- civil twilight


_LIGHTING_NAMES: Final = {"d": "day", "m": "twilight", "n": "night"}
"""The place's lighting, by `_camera_mode`'s mode for it."""


@dataclass(frozen=True, slots=True)
class _Capture:
    at: datetime
    target: str
    """Its tracking-reference command (unused at a fixed attitude)."""
    camera_mode: str
    about: str
    """What it's of, for the notes."""


CAMERA_CAPTURE_BLOBS: Final = {
    "camera_capture_v3": "v3: camera_setup once per pass",
    "camera_capture_v2": "v2: camera_setup before each capture",
}
"""The camera capture blobs photos can be planned with, newest first. v3 leaves
the camera on while more captures are pending, so only a pass's first needs a
camera_setup; v2 turns it off after each."""


MIN_SUN_TRACKING_SEC: Final = 20 * 60
"""Sun tracking (mode 6) at least this long before point tracking (mode 7)
again (ADCS mode 6-7 hysteresis): photo passes closer stay one, tracking."""


ADCS_SETTLE_SEC: Final = 8 * 60
"""Default time to slew and settle after an ADCS maneuver (a tracking mode, or
commanded angles), before the first photo."""


@dataclass(frozen=True, slots=True)
class _Timing:
    setup_lead_sec: float = 10
    """camera_setup -> capture."""
    retarget_after_sec: float = 15
    """capture -> the next capture's target."""
    mode_lead_sec: float = ADCS_SETTLE_SEC
    """Tracking mode -> first capture (its target 5 s before that), or
    fixed-attitude mode -> first capture (its angles 5 s after that)."""
    min_gap_sec: float = 5
    """Between any two commands."""
    min_sun_tracking_sec: float = MIN_SUN_TRACKING_SEC


def _starts_new_pass(
    prev: datetime,
    at: datetime,
    sunlit_after: Callable[[datetime], datetime],
    timing: _Timing,
) -> bool:
    """Whether a capture `at` gets its own tracking pass after one at `prev`
    (else it joins that pass): only if sun tracking, from out of eclipse
    after `prev`, would last `timing.min_sun_tracking_sec` before its
    tracking mode, as `_tracking_pass_rows` times them."""
    s = timedelta(seconds=1)
    sun_at = sunlit_after(prev + timing.setup_lead_sec * s)
    return at - timing.mode_lead_sec * s >= sun_at + timing.min_sun_tracking_sec * s


def _hold_attitude_rows(
    mode_at: datetime,
    rpy_deg: tuple[float, float, float],
    min_gap_sec: float,
    purpose: str,
) -> list[tuple[datetime, str, str]]:
    """XYZ-wheel mode at `mode_at`, then the angles to hold."""
    roll, pitch, yaw = rpy_deg
    return [
        (mode_at, XYZ_WHEEL_MODE_COMMAND, "Fixed attitude"),
        (
            mode_at + timedelta(seconds=min_gap_sec),
            f"CTS1+adcs_set_commanded_attitude_angles({roll:g},{pitch:g},{yaw:g})",
            f"Hold ({roll:g}, {pitch:g}, {yaw:g}) (roll, pitch, yaw) for {purpose}"
            + ("; yaw's sign on the satellite is unverified" if yaw else ""),
        ),
    ]


def _tracking_pass_rows(  # noqa: PLR0913
    captures: list[_Capture],
    sunlit_after: Callable[[datetime], datetime],
    timing: _Timing,
    filename_format: str = CAMERA_FILENAME_FORMAT,
    capture_blob: str = "camera_capture_v3",
    *,
    camera_setup: bool = True,
    rpy_deg: tuple[float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """One pass of tracked photos: the first target, tracking mode, then a
    setup and capture each (each next target just after the capture before;
    with `capture_blob` v3, a setup before the first capture only, or none
    without `camera_setup`: v3 sets the camera up itself), and sun
    tracking again once `sunlit_after` the last capture's setup lead. With
    `rpy_deg`, holds that fixed attitude instead of tracking the targets."""
    s = timedelta(seconds=1)
    if capture_blob not in CAMERA_CAPTURE_BLOBS:
        msg = f"Unknown camera capture blob {capture_blob!r}."
        raise ValueError(msg)
    prefix = mpi_ops.camera_capture_prefix(capture_blob)
    setup_each = capture_blob == "camera_capture_v2"
    rows: list[tuple[datetime, str, str]] = []
    for i, c in enumerate(captures):
        if rpy_deg is not None:
            if i == 0:
                rows += _hold_attitude_rows(
                    c.at - timing.mode_lead_sec * s,
                    rpy_deg,
                    timing.min_gap_sec,
                    "aurora/STEVE photos",
                )
        elif i == 0:
            mode_at = c.at - timing.mode_lead_sec * s
            rows.append(
                (mode_at - timing.min_gap_sec * s, c.target, f"Aim at {c.about}")
            )
            rows.append((mode_at, pointing.TRACKING_MODE_COMMAND, "Point tracking"))
        else:
            rows.append(
                (
                    captures[i - 1].at + timing.retarget_after_sec * s,
                    c.target,
                    f"Aim at {c.about}",
                )
            )
        location = c.at.strftime(filename_format)
        if setup_each or (i == 0 and camera_setup):
            rows.append(
                (
                    c.at - timing.setup_lead_sec * s,
                    CAMERA_SETUP_COMMAND,
                    f"Set up camera for {location}",
                )
            )
        rows.append(
            (
                c.at,
                f"{prefix}{location};{c.camera_mode})",
                f"Photo of {c.about}",
            )
        )
    rows.append(
        (
            sunlit_after(captures[-1].at + timing.setup_lead_sec * s),
            pointing.SUN_TRACKING_MODE_COMMAND,
            "Sun tracking, out of eclipse",
        )
    )
    return [
        {"mode": "Single", "tsexec_start": format_time(t), "telecommand": c, "notes": n}
        for t, c, n in rows
    ]


def _add_make_directory_rows(
    rows: list[dict[str, Any]], lead_sec: float
) -> list[dict[str, Any]]:
    """`rows`, with an fs_make_directory of its folder `lead_sec` before each
    of a folder's first `MAKE_DIRECTORY_REPEATS` captures."""
    made: Counter[str] = Counter()
    added: list[dict[str, Any]] = []
    for r in rows:
        if not r["telecommand"].startswith(mpi_ops.CAMERA_CAPTURE_PREFIXES):
            continue
        location = mpi_ops.filename_arg(r["telecommand"]) or ""
        folder = location.rsplit("/", 1)[0]
        made[folder] += 1
        if made[folder] <= MAKE_DIRECTORY_REPEATS:
            at = parse_stored_time(r["tsexec_start"]) - timedelta(seconds=lead_sec)
            added.append(
                {
                    "mode": "Single",
                    "tsexec_start": format_time(at),
                    "telecommand": f"CTS1+fs_make_directory({folder})",
                    "notes": f"Make {folder} ({made[folder]} of "
                    f"{MAKE_DIRECTORY_REPEATS}, in case one's missed)",
                }
            )
    return sorted(rows + added, key=lambda r: r["tsexec_start"])


def _check_tracking_rows(rows: list[dict[str, Any]], min_gap_sec: float) -> None:
    """Raise ValueError on commands closer than `min_gap_sec`, or a control
    mode the same as the one before (it's kept, so that'd be redundant)."""
    times = [parse_stored_time(r["tsexec_start"]) for r in rows]
    for (a, ra), (b, rb) in itertools.pairwise(zip(times, rows, strict=True)):
        if (b - a).total_seconds() < min_gap_sec:
            msg = (
                f"Commands under {min_gap_sec:g} s apart: {ra['telecommand']} at "
                f"{a:%H:%M:%S}, {rb['telecommand']} at {b:%H:%M:%S}."
            )
            raise ValueError(msg)
    modes = [
        r["telecommand"] for r in rows if "attitude_control_mode" in r["telecommand"]
    ]
    for a, b in itertools.pairwise(modes):
        if a == b:
            msg = f"Control mode set twice in a row: {a}"
            raise ValueError(msg)


_MAG_STEP_SAMPLES: Final = 15
"""Field lines traced every this many seconds (the slow part). Within the
aurora/STEVE bands, interpolating from 15 s is within 0.01 deg QD latitude and
0.002 h MLT of tracing every second."""


def _ephemeris(
    tle: sk.TLE, start: datetime, end: datetime, *, magnetic: bool
) -> tuple[list[datetime], mpi_ops.Ephemeris]:
    """Every second from `start` to `end` (magnetic coordinates only roughly,
    unless `magnetic`). Shared between calls (the page recounts on every
    edit): don't modify it."""
    return _cached_ephemeris(tuple(tle.to_2line()), start, end, magnetic=magnetic)


@functools.lru_cache(maxsize=8)
def _cached_ephemeris(
    tle_lines: tuple[str, ...], start: datetime, end: datetime, *, magnetic: bool
) -> tuple[list[datetime], mpi_ops.Ephemeris]:
    step = timedelta(seconds=mpi_ops.TIME_STEP_SEC)
    times = [start + i * step for i in range(int((end - start) / step) + 1)]
    tle = sk.TLE.from_lines(list(tle_lines))
    assert isinstance(tle, sk.TLE)  # Two lines make one.
    eph = mpi_ops.propagate(
        tle,
        times,
        mc.IgrfModel.at_year(start.year),
        mag_step_samples=_MAG_STEP_SAMPLES if magnetic else len(times),
    )
    for field in fields(eph):
        getattr(eph, field.name).flags.writeable = False
    return times, eph


def _sunlit_after(
    tle: sk.TLE, times: list[datetime], eph: mpi_ops.Ephemeris
) -> Callable[[datetime], datetime]:
    def sunlit_after(t: datetime) -> datetime:
        """The first time from `t` the satellite's in full sun -- past `times`'
        end if need be (an eclipse is well under an orbit)."""
        i = max(0, int((t - times[0]).total_seconds() / mpi_ops.TIME_STEP_SEC))
        if i < len(times):
            lit = np.flatnonzero(eph.sun_fraction[i:] >= 1)
            if lit.size:
                return times[i + int(lit[0])]
        more_times, more = _ephemeris(tle, t, t + timedelta(hours=2), magnetic=False)
        lit = np.flatnonzero(more.sun_fraction >= 1)
        if not lit.size:
            msg = f"No sunlight in the 2 h from {t:%Y-%m-%d %H:%M:%S}."
            raise ValueError(msg)
        return more_times[int(lit[0])]

    return sunlit_after


SWEEP_COMMAND_DEG: Final = 90
"""Roll commanded each way in a roll sweep: far past the photos' rolls, so it
crosses them fast (not further: past +-90 is unconfirmed on the ADCS)."""
SWEEP_LEG_SEC: Final = 30
"""Between a sweep's reversals. A capture blocks later commands (7.6-13.7 s for
50 flown at night), so one must fit between its roll and the next reversal."""
SWEEP_SPIN_UP_LEGS: Final = 2
"""Legs before the first photo, for the swing to become steady (the first
photo's roll is still ~4 deg short)."""
SWEEP_PHOTOS: Final = ((-30, 8), (30, 8), (-15, 11), (15, 11), (0, 14), (0, 14))
"""Each leg's photo in turn: (roll in deg, s after the leg's reversal), by
`pointing.roll_response` with the ~0.5 s from command to capture. Even legs
roll up, so meet the negative rolls first; odd ones the positive."""


def _sweep_pass_rows(  # noqa: C901, PLR0913
    crossings: list[tuple[datetime, datetime]],
    earliest: datetime,
    sunlit_after: Callable[[datetime], datetime],
    scene: Callable[[datetime], tuple[str, str]],
    filename_format: str,
    min_gap_sec: float,
    *,
    camera_setup: bool,
) -> list[dict[str, Any]]:
    """One roll-sweep pass: settle at zero in XYZ-wheel mode, then roll
    commands of +-`SWEEP_COMMAND_DEG` in turn around `crossings`, with a photo a
    leg (`SWEEP_PHOTOS`) while in one, level again after, and sun tracking once
    sunlit. No command before `earliest`. `scene` gives a photo's camera mode and
    what it's of. [] if no photo fits."""
    s = timedelta(seconds=1)
    leg = SWEEP_LEG_SEC * s
    settle = (ADCS_SETTLE_SEC + min_gap_sec) * s
    spin_up = SWEEP_SPIN_UP_LEGS * leg + SWEEP_PHOTOS[0][1] * s
    # When to sweep: crossings too close to level out between are one sweep.
    sweeps: list[tuple[datetime, datetime]] = []
    for a, b in crossings:
        first = max(a - spin_up, earliest + settle)
        if sweeps and first < sweeps[-1][1] + 4 * leg:
            sweeps[-1] = (sweeps[-1][0], max(b, sweeps[-1][1]))
        else:
            sweeps.append((first, b))

    prefix = mpi_ops.camera_capture_prefix("camera_capture_v3")
    rows: list[tuple[datetime, str, str]] = []
    level = "CTS1+adcs_set_commanded_attitude_angles(0,0,0)"
    n_photos = 0
    for first, last in sweeps:
        photos: dict[int, tuple[datetime, int]] = {}
        n = SWEEP_SPIN_UP_LEGS
        while first + n * leg <= last:
            roll, offset = SWEEP_PHOTOS[(n - SWEEP_SPIN_UP_LEGS) % len(SWEEP_PHOTOS)]
            at = first + n * leg + offset * s
            if any(a <= at <= b for a, b in crossings):
                photos[n] = (at, roll)
            n += 1
        if not photos:
            continue
        if not rows:
            rows += _hold_attitude_rows(
                first - settle, (0, 0, 0), min_gap_sec, "settling before a roll sweep"
            )
        end = max(photos) + 1
        for n in range(end):
            deg = SWEEP_COMMAND_DEG if n % 2 == 0 else -SWEEP_COMMAND_DEG
            rows.append(
                (
                    first + n * leg,
                    f"CTS1+adcs_set_commanded_attitude_angles({deg},0,0)",
                    f"Roll sweep: toward {deg:+d}°, reversed before it gets there",
                )
            )
            if n not in photos:
                continue
            at, roll = photos[n]
            location = at.strftime(filename_format)
            if n_photos == 0 and camera_setup:
                # In the leg before: it'd hold up this one's reversal.
                rows.append(
                    (
                        first + (n - 1) * leg + 10 * s,
                        CAMERA_SETUP_COMMAND,
                        f"Set up camera for {location}",
                    )
                )
            mode, about = scene(at)
            rows.append(
                (
                    at,
                    f"{prefix}{location};{mode})",
                    f"Photo of {about}, rolling through about {roll}° "
                    f"{'up' if n % 2 == 0 else 'down'}",
                )
            )
            n_photos += 1
        rows.append((first + end * leg, level, "End of roll sweep: level again"))
    if not rows:
        return []
    # Level first (about a minute), then sun tracking.
    back = sunlit_after(rows[-1][0] + 60 * s)
    rows.append(
        (back, pointing.SUN_TRACKING_MODE_COMMAND, "Sun tracking, out of eclipse")
    )
    return [
        {"mode": "Single", "tsexec_start": format_time(t), "telecommand": c, "notes": n}
        for t, c, n in rows
    ]


AURORA_REGIONS: Final = ("aurora", "steve")
REGION_LABELS: Final = {"aurora": "Aurora", "steve": "STEVE"}


def region_photo_rows(  # noqa: C901, PLR0912, PLR0913, PLR0915
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    *,
    regions: tuple[str, ...] = AURORA_REGIONS,
    hemispheres: tuple[mpi_ops.Hemisphere, ...] = ("north", "south"),
    every_sec: float = 60,
    night_sun_elevation_deg: float = -12,
    merge_gap_sec: float = 60,
    setup_lead_sec: float = 10,
    daily_folders: bool = False,
    capture_blob: str = "camera_capture_v3",
    camera_setup: bool = True,
    rpy_deg: tuple[float, float, float] | None = None,
    roll_sweep: bool = False,
) -> list[dict[str, Any]]:
    """Tracked photos of the aurora/STEVE right under the satellite: on each
    nighttime crossing of `regions` (as `cts1_plan_mpi_ops` defines them; night
    = ground Sun below `night_sun_elevation_deg` throughout), a capture every
    `every_sec` while inside, each aimed at the sub-satellite point at its
    region's emission height (`pointing.EMISSION_HEIGHT_KM`), its camera setup
    `setup_lead_sec` before it (with `capture_blob` v3, before a pass's first
    only, and only with `camera_setup`). Crossings under `merge_gap_sec` apart,
    or too soon for sun tracking between (`_starts_new_pass`), are one pass.
    With `daily_folders`, photos go in a new folder per UTC day
    (`_add_make_directory_rows` makes it).

    With `rpy_deg` (roll, pitch, yaw), no tracking: each pass holds that fixed
    attitude to the orbit frame (mode 5) throughout, commanded
    `ADCS_SETTLE_SEC` before its first photo.

    With `roll_sweep` (not with `rpy_deg`), each pass rolls back and forth fast
    instead (`_sweep_pass_rows`), its photos timed by the sweep: `every_sec` and
    `setup_lead_sec` are unused, and `capture_blob` must be v3 (v2 needs a
    setup before each, which would hold up the reversals).

    Raises:
        ValueError: If `every_sec` is too short for the setup lead, an angle's
            over 90 deg, or commands would be too close (see
            `_check_tracking_rows`).
    """
    timing = _Timing(setup_lead_sec=setup_lead_sec)
    if roll_sweep:
        if rpy_deg is not None or capture_blob != "camera_capture_v3":
            msg = "A roll sweep needs camera_capture_v3, and no fixed attitude."
            raise ValueError(msg)
        every_sec = 2 * SWEEP_LEG_SEC  # Unused: just valid.
        timing = _Timing(
            # Settling and spin-up, and up to a leg and a minute after the last.
            mode_lead_sec=ADCS_SETTLE_SEC
            + timing.min_gap_sec
            + (SWEEP_SPIN_UP_LEGS + 1) * SWEEP_LEG_SEC
            + SWEEP_PHOTOS[0][1]
            + 60,
        )
    if rpy_deg is not None:
        if any(abs(a) > 90 for a in rpy_deg):  # noqa: PLR2004
            msg = f"Attitude {rpy_deg} has an angle over 90°."
            raise ValueError(msg)
        timing = _Timing(
            setup_lead_sec=setup_lead_sec,
            retarget_after_sec=0,  # No targets.
            mode_lead_sec=ADCS_SETTLE_SEC + timing.min_gap_sec,
        )
    filename_format = (
        CAMERA_DAILY_FILENAME_FORMAT if daily_folders else CAMERA_FILENAME_FORMAT
    )
    if capture_blob == "camera_capture_v2":
        shortest = setup_lead_sec + timing.retarget_after_sec + timing.min_gap_sec
        why = f"with a {setup_lead_sec:g} s setup"
        then = "to its setup"
    else:  # No setup between captures.
        shortest = timing.retarget_after_sec + timing.min_gap_sec
        why, then = f"with {capture_blob}", "to the capture"
    if every_sec < shortest:
        msg = f"Photo every must be at least {shortest:g} s {why} " + (
            f"(the next target goes {timing.retarget_after_sec:g} s after a "
            f"capture, then {timing.min_gap_sec:g} s {then})."
            if rpy_deg is None
            else f"(commands go {timing.min_gap_sec:g} s apart)."
        )
        raise ValueError(msg)
    times, eph = _ephemeris(tle, start, end, magnetic=True)
    ground_sun = orbit.ground_sun_elevation_deg(
        times, eph.latitude_deg, eph.longitude_deg
    )
    night = ground_sun < night_sun_elevation_deg
    defaults = mpi_ops.Args()
    crossings: list[tuple[datetime, datetime, str]] = []
    for region in mpi_ops._build_regions(mpi_ops.Args(regions=regions)):  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        for hemisphere in hemispheres:
            for a, b in mpi_ops._mask_to_intervals(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                mpi_ops.in_region_mask(region, hemisphere, eph), times
            ):
                ia, ib = times.index(a), times.index(b)
                if (
                    b - a
                ).total_seconds() >= defaults.min_crossing_duration_sec and night[
                    ia : ib + 1
                ].all():
                    crossings.append((a, b, region.name))
    # A crossing under `merge_gap_sec` after another, or too soon for sun
    # tracking in between (`_starts_new_pass`), joins its pass.
    sunlit_after = _sunlit_after(tle, times, eph)
    lead = timedelta(seconds=timing.mode_lead_sec + timing.min_gap_sec)
    passes: list[list[tuple[datetime, datetime, str]]] = []
    for c in sorted(crossings):
        if passes and (
            (c[0] - passes[-1][-1][1]).total_seconds() <= merge_gap_sec
            or not _starts_new_pass(passes[-1][-1][1], c[0], sunlit_after, timing)
        ):
            passes[-1].append(c)
        else:
            passes.append([c])

    # Its first target and tracking mode go before the first capture.
    earliest = start + lead
    rows: list[dict[str, Any]] = []

    def scene(t: datetime) -> tuple[str, str]:
        """For a roll-sweep photo at `t`: its camera mode, and what it's of."""
        i = times.index(t)
        inside = next(name for a, b, name in crossings if a <= t <= b)
        return _camera_mode(float(ground_sun[i])), (
            f"{REGION_LABELS[inside]} from over "
            f"({float(eph.latitude_deg[i]):.2f}, {float(eph.longitude_deg[i]):.2f})"
        )

    for crossings_ in passes:
        if roll_sweep:
            rows += _sweep_pass_rows(
                [(a, b) for a, b, _ in crossings_],
                start,
                sunlit_after,
                scene,
                filename_format,
                timing.min_gap_sec,
                camera_setup=camera_setup,
            )
            continue
        captures: list[_Capture] = []
        t = crossings_[0][0]
        while t <= crossings_[-1][1]:
            inside = next((name for a, b, name in crossings_ if a <= t <= b), None)
            if inside is None:  # Between crossings: on to the next one.
                t = next(a for a, _, _ in crossings_ if a > t)
                continue
            if t >= earliest:
                i = times.index(t)
                lat, lon = float(eph.latitude_deg[i]), float(eph.longitude_deg[i])
                height_km = pointing.EMISSION_HEIGHT_KM[inside]
                captures.append(
                    _Capture(
                        at=t,
                        target=pointing.tracking_reference_command(
                            lat, lon, height_km * 1000
                        ),
                        # By the scene's lighting, not the satellite's: it can
                        # leave eclipse over still-dark ground.
                        camera_mode=_camera_mode(float(ground_sun[i])),
                        about=(
                            f"{REGION_LABELS[inside]} at {height_km:g} km below "
                            f"({lat:.2f}, {lon:.2f})"
                            if rpy_deg is None
                            # Not "below": the attitude may look elsewhere.
                            else f"{REGION_LABELS[inside]} from over "
                            f"({lat:.2f}, {lon:.2f})"
                        ),
                    )
                )
            t += timedelta(seconds=every_sec)
        if captures:
            rows.extend(
                _tracking_pass_rows(
                    captures,
                    sunlit_after,
                    timing,
                    filename_format,
                    capture_blob,
                    camera_setup=camera_setup,
                    rpy_deg=rpy_deg,
                )
            )
    rows.sort(key=lambda r: r["tsexec_start"])
    if daily_folders:
        # A sweep's go in the leg before, clear of the reversal.
        sweep_lead = max(offset for _, offset in SWEEP_PHOTOS) + timing.min_gap_sec
        rows = _add_make_directory_rows(
            rows, sweep_lead if roll_sweep else timing.min_gap_sec
        )
    _check_tracking_rows(rows, timing.min_gap_sec)
    return rows


def region_photo_moon_note(rows: list[dict[str, Any]]) -> str:
    """Whether moonlight might hide faint aurora in `region_photo_rows`' photos:
    how many the Moon's up for, seen from the ground each is over (from its
    notes), and how lit it is halfway through them. "" with no photos."""
    photos = [
        (parse_stored_time(r["tsexec_start"]), float(at[1]), float(at[2]))
        for r in rows
        if r["telecommand"].startswith(mpi_ops.CAMERA_CAPTURE_PREFIXES)
        and (at := re.search(r"(?:below|over) \((-?[\d.]+), (-?[\d.]+)\)", r["notes"]))
    ]
    if not photos:
        return ""
    elevations = [orbit.ground_moon_elevation_deg(*p) for p in photos]
    up = sum(e > 0 for e in elevations)
    if not up:
        return "🌑 Dark: the Moon is below the horizon for every photo."
    phase, lit = orbit.moon_phase(photos[len(photos) // 2][0])
    note = (
        f"{phase.split()[0]} Moonlit: the Moon is up for {up} of "
        f"{plural(len(photos), 'photo')} ({lit:.0%} lit, up to "
        f"{max(elevations):.0f}° high)."
    )
    if lit >= 0.5:  # noqa: PLR2004 -- a half Moon's only ~1/10 as bright as a full one
        note += " Faint aurora may be hard to see over snow or cloud."
    return note


def parse_places(
    text: str, problems: list[str] | None = None
) -> list[tuple[float, float, float]]:
    """Places pasted one per line (from a spreadsheet, or typed): latitude,
    longitude and optional height (m), split by tabs, commas, semicolons or
    spaces. Blank lines are skipped. With `problems`, a bad line's message is
    added to it and the line skipped, instead of raising.

    Raises:
        ValueError: On a line that isn't 2 or 3 numbers in range.
    """
    places: list[tuple[float, float, float]] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            # U+2212 MINUS SIGN, as copied from e.g. Wikipedia coordinates.
            ascii_line = line.strip().replace("\u2212", "-")
            nums = [float(x) for x in re.split(r"[\s,;]+", ascii_line)]
        except ValueError:
            nums = []
        if len(nums) not in {2, 3} or not (
            -90 <= nums[0] <= 90 and -180 <= nums[1] <= 180  # noqa: PLR2004
        ):
            msg = f"Line {n} isn't latitude, longitude[, height m]: {line.strip()!r}"
            if problems is None:
                raise ValueError(msg)
            problems.append(msg)
            continue
        places.append((nums[0], nums[1], nums[2] if len(nums) == 3 else 0))  # noqa: PLR2004
    return places


def place_photo_rows(  # noqa: C901, PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    *,
    places: Sequence[tuple[float, float, float, float]],
    tolerance_deg: float = 5,
    mode_lead_sec: float = ADCS_SETTLE_SEC,
    setup_lead_sec: float = 10,
    daily_folders: bool = False,
    capture_blob: str = "camera_capture_v3",
    camera_setup: bool = True,
    problems: list[str] | None = None,
    details: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """A tracked photo of each of `places` (geodetic latitude, longitude,
    height in m above the ellipsoid, and look angle off nadir: negative looks
    back after passing), in the order
    given: each planned (as `_place_photo_rows`) from after the one before's
    last command. With
    `daily_folders`, `capture_blob` and `camera_setup`, as `region_photo_rows`. With
    `problems`, it gets one
    entry per place: why it can't be planned ("" if it was), and those are
    skipped instead of raising. With `details`, it gets one dict per place:
    "closest", its closest approach (time, degrees off nadir) on its chosen
    pass (if not planned, in the whole range; None if never seen); and, if
    planned, at the photo, "sun_at_place_deg" (the Sun's elevation there) and
    "satellite_sun" (the fraction of the Sun the satellite sees: 0 in umbra).

    Raises:
        ValueError: If there are no places, or the satellite never sees one.
    """
    if not places:
        msg = "No places given."
        raise ValueError(msg)
    timing = _Timing(mode_lead_sec=mode_lead_sec, setup_lead_sec=setup_lead_sec)
    if mode_lead_sec < setup_lead_sec + timing.min_gap_sec:
        msg = (
            f"Point tracking must be at least {setup_lead_sec + timing.min_gap_sec:g}"
            f" s with a {setup_lead_sec:g} s setup (tracking mode first)."
        )
        raise ValueError(msg)
    filename_format = (
        CAMERA_DAILY_FILENAME_FORMAT if daily_folders else CAMERA_FILENAME_FORMAT
    )
    sunlit_after = _sunlit_after(tle, *_ephemeris(tle, start, end, magnetic=False))
    passes: list[list[_Capture]] = []
    after = start
    for lat, lon, height, look_angle_deg in places:
        try:
            capture, info = _place_photo_rows(
                tle,
                after,
                end,
                latitude_deg=lat,
                longitude_deg=lon,
                height_m=height,
                look_angle_deg=look_angle_deg,
                tolerance_deg=tolerance_deg,
                timing=timing,
            )
        except ValueError as exc:
            msg = f"({lat:g}, {lon:g}): {exc}"
            # Seen in the whole range, just not after `after`: say so, and when.
            near = _closest_approach(tle, start, end, lat, lon, height)
            info = {"closest": near}
            if near:
                msg = (
                    f"({lat:g}, {lon:g}): Not enough time: closest approach "
                    f"{format_time(near[0])} at {near[1]:.0f}°"
                )
            if problems is None:
                raise ValueError(msg) from exc
            problems.append(msg)
        else:
            # Several in one pass when sun tracking between would be too short.
            if passes and not _starts_new_pass(
                passes[-1][-1].at, capture.at, sunlit_after, timing
            ):
                passes[-1].append(capture)
            else:
                passes.append([capture])
            # The next's target, then its tracking lead (`_place_photo_rows`).
            after = capture.at + timedelta(seconds=timing.retarget_after_sec)
            if problems is not None:
                problems.append("")
        if details is not None:
            details.append(info)
    rows = [
        r
        for captures in passes
        for r in _tracking_pass_rows(
            captures,
            sunlit_after,
            timing,
            filename_format,
            capture_blob,
            camera_setup=camera_setup,
        )
    ]
    if daily_folders:
        rows = _add_make_directory_rows(rows, timing.min_gap_sec)
    _check_tracking_rows(rows, timing.min_gap_sec)
    return rows


_HALF_PASS: Final = timedelta(minutes=20)
"""Longer than half a LEO pass, shorter than half an orbit (~95 min): one pass."""


def _closest_approach(  # noqa: PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    latitude_deg: float,
    longitude_deg: float,
    height_m: float,
) -> tuple[datetime, float] | None:
    """When the satellite, seeing the place, is nearest overhead of it between
    `start` and `end`, and how far off nadir it is then (None if it never sees
    it)."""
    if start >= end:
        return None
    times, eph = _ephemeris(tle, start, end, magnetic=False)
    sat = pointing.geodetic_to_ecef_m(
        eph.latitude_deg, eph.longitude_deg, eph.altitude_km * 1000
    )
    place = pointing.geodetic_to_ecef_m(latitude_deg, longitude_deg, height_m)
    visible = pointing.elevation_deg(place, latitude_deg, longitude_deg, sat) > 0
    if not visible.any():
        return None
    off_nadir = np.where(visible, pointing.off_nadir_deg(sat, place), np.inf)
    i = int(np.argmin(off_nadir))
    return times[i], float(off_nadir[i])


def _place_photo_rows(  # noqa: PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    *,
    latitude_deg: float,
    longitude_deg: float,
    height_m: float,
    look_angle_deg: float,
    tolerance_deg: float,
    timing: _Timing,
) -> tuple[_Capture, dict[str, Any]]:
    """A tracked photo of a place (geodetic, `height_m` above the ellipsoid)
    seen `look_angle_deg` off nadir -- larger shows more of Earth's curve, up
    to the horizon (~68 deg), past which there's space. On the first pass
    between `start` and `end` that gets within `tolerance_deg` of it (as the
    satellite approaches; if negative, as it recedes, looking back), else the
    pass that gets closest, at least `timing.mode_lead_sec` (point tracking or
    settling on a new target) and `min_gap_sec` (its target first) after
    `start`. With its `place_photo_rows` details.

    Raises:
        ValueError: If the satellite never sees the place in that time.
    """
    if start >= end:
        msg = "The satellite never sees that place in the time range."
        raise ValueError(msg)
    times, eph = _ephemeris(tle, start, end, magnetic=False)
    sat = pointing.geodetic_to_ecef_m(
        eph.latitude_deg, eph.longitude_deg, eph.altitude_km * 1000
    )
    place = pointing.geodetic_to_ecef_m(latitude_deg, longitude_deg, height_m)
    off_nadir = pointing.off_nadir_deg(sat, place)
    visible = pointing.elevation_deg(place, latitude_deg, longitude_deg, sat) > 0
    earliest = int(timing.mode_lead_sec + timing.min_gap_sec)
    visible[:earliest] = False  # Room for its target and tracking mode first.

    best: tuple[float, int, int] | None = None  # (miss, sample, closest)
    for a, b in mpi_ops._mask_to_intervals(visible, times):  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        ia, ib = times.index(a), times.index(b)
        closest = ia + int(np.argmin(off_nadir[ia : ib + 1]))
        # Approaching (>= 0) or receding (< 0): the sample nearest the angle.
        lo, hi = (ia, closest) if look_angle_deg >= 0 else (closest, ib)
        i = lo + int(np.argmin(np.abs(off_nadir[lo : hi + 1] - abs(look_angle_deg))))
        miss = abs(float(off_nadir[i]) - abs(look_angle_deg))
        if best is None or miss < best[0]:
            best = (miss, i, closest)
        if miss <= tolerance_deg:
            break
    if best is None:
        msg = "The satellite never sees that place in the time range."
        raise ValueError(msg)
    _, i, closest = best
    sun_el = float(
        orbit.ground_sun_elevation_deg([times[i]], latitude_deg, longitude_deg)[0]
    )
    capture = _Capture(
        at=times[i],
        target=pointing.tracking_reference_command(
            latitude_deg, longitude_deg, height_m
        ),
        camera_mode=_camera_mode(sun_el),
        about=(
            f"({latitude_deg:g}, {longitude_deg:g}"
            f"{f', {height_m:g} m' if height_m else ''}), "
            f"{'-' if look_angle_deg < 0 else ''}{float(off_nadir[i]):.0f}° off-nadir, "
            f"{_LIGHTING_NAMES[_camera_mode(sun_el)]} (Sun {sun_el:.0f}°)"
        ),
    )
    return capture, {
        # The whole pass: not cut short by `start` or the lead.
        "closest": _closest_approach(
            tle,
            times[i] - _HALF_PASS,
            times[i] + _HALF_PASS,
            latitude_deg,
            longitude_deg,
            height_m,
        )
        or (times[closest], float(off_nadir[closest])),
        "sun_at_place_deg": sun_el,
        "satellite_sun": float(eph.sun_fraction[i]),
    }


XYZ_WHEEL_MODE_COMMAND: Final = "CTS1+adcs_attitude_control_mode(5,0)"
"""Fixed attitude to the orbit frame: held at `adcs_set_commanded_attitude_angles`."""

CALIBRATION_ATTITUDES: Final = {
    "nadir": ((0.0, 0.0, 0.0), "Nadir", "the capture delay"),
    "yaw+": ((0.0, 0.0, 30.0), "Yaw +30°", "the picture's rotation with yaw"),
    "yaw-": ((0.0, 0.0, -30.0), "Yaw -30°", "the picture's rotation with yaw"),
    "roll+": ((20.0, 0.0, 0.0), "Roll +20°", "the rotation with roll (left of track)"),
    "roll-": (
        (-20.0, 0.0, 0.0),
        "Roll -20°",
        "the rotation with roll (right of track)",
    ),
}
"""Name: (commanded (roll, pitch, yaw), label, what it measures), for
calibrating the Image Map's camera model (`image_map.camera_at`): mode 5
holds the attitude, so the time from capture trigger to exposure shows as an
along-track offset (a tracking pass hides it); yaw alone and roll alone
separate which one the picture's rotation follows."""

_EARTH_RATE_RAD_S: Final = 7.2921159e-5


def _boresight(
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    rpy_deg: tuple[float, float, float],
) -> tuple[list[datetime], np.ndarray, np.ndarray]:
    """Each second from `start` to `end`: (times, the satellite's Earth-fixed
    position (m), the camera's boresight (unit) at the fixed orbit-frame
    attitude `rpy_deg`). The orbit frame is `image_map.camera_at`'s (from the
    inertial velocity: x forward, y right of track, z down): positive pitch
    looks forward, positive roll left, and yaw turns the picture without
    moving its centre."""
    times, eph = _ephemeris(tle, start, end, magnetic=False)
    r = pointing.geodetic_to_ecef_m(
        eph.latitude_deg, eph.longitude_deg, eph.altitude_km * 1000
    )
    v = np.gradient(r, axis=0) / mpi_ops.TIME_STEP_SEC
    v += np.cross([0.0, 0.0, _EARTH_RATE_RAD_S], r)  # Earth-fixed to inertial
    z = -r / np.linalg.norm(r, axis=1, keepdims=True)
    y = -np.cross(r, v)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    x = np.cross(y, z)
    roll, pitch, _ = np.radians(rpy_deg)
    bore = (
        np.sin(pitch) * np.cos(roll) * x
        - np.sin(roll) * y
        + np.cos(pitch) * np.cos(roll) * z
    )
    return times, r, bore


def _boresight_off_deg(
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    place: tuple[float, float],
    rpy_deg: tuple[float, float, float],
) -> tuple[list[datetime], np.ndarray, np.ndarray]:
    """Each second from `start` to `end` (as `_boresight`): (times, the angle
    between the boresight and the place (latitude, longitude, on the
    ellipsoid), whether the satellite sees it)."""
    times, r, bore = _boresight(tle, start, end, rpy_deg)
    lat, lon = place
    place_m = pointing.geodetic_to_ecef_m(lat, lon, 0.0)
    to_place = place_m - r
    to_place /= np.linalg.norm(to_place, axis=1, keepdims=True)
    off = np.degrees(np.arccos(np.clip(np.sum(bore * to_place, axis=1), -1, 1)))
    visible = pointing.elevation_deg(place_m, lat, lon, r) > 0
    return times, off, visible


def _calibration_centre(  # noqa: PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    place: tuple[float, float],
    rpy_deg: tuple[float, float, float],
    tolerance_deg: float,
    *,
    daylight_only: bool,
) -> tuple[datetime, float] | None:
    """(when, how far off the picture's centre): the boresight nearest the
    place on the first pass between `start` and `end` within `tolerance_deg`,
    else the closest. None if the satellite never sees it (by day, if
    `daylight_only`)."""
    if start >= end:
        return None
    times, off, visible = _boresight_off_deg(tle, start, end, place, rpy_deg)
    if daylight_only:
        visible &= orbit.ground_sun_elevation_deg(times, *place) >= 0
    best: tuple[datetime, float] | None = None
    for a, b in mpi_ops._mask_to_intervals(visible, times):  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        ia, ib = times.index(a), times.index(b)
        i = ia + int(np.argmin(off[ia : ib + 1]))
        if best is None or off[i] < best[1]:
            best = (times[i], float(off[i]))
        if off[i] <= tolerance_deg:
            break
    return best


MIN_COAST_SUN_DEG: Final = 10.0
"""The Sun's lowest for a coast photo by day: lower, and the land's in long
shadow and ice coasts show little contrast."""
COAST_MAX_LAT_DEG: Final = 65.0
"""The default furthest from the equator for a coast spot: past it, most
coasts are ice against sea ice, and polar summer keeps the Sun up there."""


def coastline_spots(  # noqa: PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    *,
    rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    daylight_only: bool = False,
    max_abs_lat_deg: float = COAST_MAX_LAT_DEG,
) -> list[tuple[datetime, float, float]]:
    """(when, latitude, longitude) the picture's centre, at the fixed
    attitude `rpy_deg` (as `calibration_photo_rows`), crosses a coastline
    (`coastline.track_crossings`) from `start` to `end`, with the Sun
    `MIN_COAST_SUN_DEG` up there (or, unless `daylight_only`, the Moon up),
    within `max_abs_lat_deg` of the equator, in time order."""
    if start >= end:
        return []
    times, r, bore = _boresight(tle, start, end, rpy_deg)
    lat, lon = pointing.ecef_to_lat_lon_deg(pointing.ray_to_ellipsoid_m(r, bore))
    at, lat, lon = coastline.track_crossings(lat, lon)
    near = np.abs(lat) <= max_abs_lat_deg
    at, lat, lon = at[near], lat[near], lon[near]
    when = [times[0] + timedelta(seconds=float(a)) for a in at]
    sun = orbit.ground_sun_elevation_deg(when, lat, lon) if when else np.array([])
    return [
        (t, round(float(la), 2), round(float(lo), 2))
        for t, la, lo, el in zip(when, lat, lon, sun, strict=True)
        if el >= MIN_COAST_SUN_DEG
        or (
            not daylight_only
            and el < 0
            and orbit.ground_moon_elevation_deg(t, la, lo) > 0
        )
    ]


def _calibration_target(  # noqa: PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    place: tuple[float, float] | None,
    spots: list[tuple[datetime, float, float]],
    rpy_deg: tuple[float, float, float],
    tolerance_deg: float,
    *,
    daylight_only: bool,
) -> tuple[datetime, float, float, float] | str:
    """The next pass's (centre photo's time, latitude, longitude, the place's
    angle off the picture's centre then) between `start` and `end`: at
    `place` (`_calibration_centre`), or with no place the first of `spots`.
    Else why not."""
    if place is None:
        spot = next(((t, la, lo) for t, la, lo in spots if start <= t <= end), None)
        if spot is None:
            return "No more lit coastline crossings in the time range."
        return (*spot, 0.0)
    lat, lon = place
    found = _calibration_centre(
        tle, start, end, place, rpy_deg, tolerance_deg, daylight_only=daylight_only
    )
    if found is None:
        return (
            f"({lat:g}, {lon:g}): the satellite never sees it"
            f"{' by day' if daylight_only else ''} in the time range."
        )
    return found[0], lat, lon, found[1]


def _light_note(at: datetime, lat: float, lon: float) -> tuple[str, dict[str, Any]]:
    """The camera mode at the place, a note of its lighting (the Moon's too
    unless day), and those numbers for `calibration_photo_rows`' details."""
    sun_el = float(orbit.ground_sun_elevation_deg([at], lat, lon)[0])
    moon_el = orbit.ground_moon_elevation_deg(at, lat, lon)
    phase, lit = orbit.moon_phase(at)
    mode = _camera_mode(sun_el)
    note = f"{_LIGHTING_NAMES[mode]} (Sun {sun_el:.0f}°"
    if mode != "d":
        note += (
            f"; Moon {moon_el:.0f}° up, {lit:.0%} lit"
            if moon_el > 0
            else ("; Moon down")
        )
    return mode, {
        "note": note + ")",
        "sun_at_place_deg": sun_el,
        "moon_at_place_deg": moon_el,
        "moon": (phase, lit),
    }


def _calibration_pass_rows(  # noqa: PLR0913
    shots: list[datetime],
    rpy_deg: tuple[float, float, float],
    about: str,
    camera_mode: str,
    timing: _Timing,
    settle_sec: float,
    filename_format: str,
    capture_blob: str,
    *,
    camera_setup: bool,
) -> list[tuple[datetime, str, str]]:
    """One fixed-attitude pass, up to its last photo: XYZ-wheel mode, the
    commanded angles `settle_sec` before the first photo, then each photo
    (with a setup before the first, or each with v2)."""
    s = timedelta(seconds=1)
    roll, pitch, yaw = rpy_deg
    attitude = f"({roll:g}, {pitch:g}, {yaw:g})"
    prefix = mpi_ops.camera_capture_prefix(capture_blob)
    rows = _hold_attitude_rows(
        shots[0] - (settle_sec + timing.min_gap_sec) * s,
        rpy_deg,
        timing.min_gap_sec,
        "calibration",
    )
    for k, at in enumerate(shots):
        location = at.strftime(filename_format)
        if capture_blob == "camera_capture_v2" or (k == 0 and camera_setup):
            rows.append(
                (
                    at - timing.setup_lead_sec * s,
                    CAMERA_SETUP_COMMAND,
                    f"Set up camera for {location}",
                )
            )
        rows.append(
            (
                at,
                f"{prefix}{location};{camera_mode})",
                f"Calibration photo {k + 1}/{len(shots)} at {attitude}: {about}",
            )
        )
    return rows


def calibration_photo_rows(  # noqa: C901, PLR0912, PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    *,
    places: Sequence[tuple[float, float]] = (),
    coast_passes: int = 0,
    coast_max_lat_deg: float = COAST_MAX_LAT_DEG,
    rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    photos: int = 3,
    every_sec: float = 20,
    settle_sec: float = ADCS_SETTLE_SEC,
    setup_lead_sec: float = 10,
    tolerance_deg: float = 8,
    daylight_only: bool = False,
    daily_folders: bool = False,
    capture_blob: str = "camera_capture_v3",
    camera_setup: bool = True,
    problems: list[str] | None = None,
    details: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """A burst of `photos` (`every_sec` apart) at a fixed attitude (mode 5 at
    `rpy_deg`, see `CALIBRATION_ATTITUDES`) for each of `places` (latitude,
    longitude), in order, or else `coast_passes` passes at `coastline_spots`
    (lit there; by day if `daylight_only`; within `coast_max_lat_deg` of the
    equator), each its own pass: XYZ-wheel
    mode, the commanded angles `settle_sec` before the first photo, the
    photos centred on when the boresight comes nearest the place, and sun
    tracking once sunlit after.
    Planned on the first pass (from `MIN_SUN_TRACKING_SEC` after the pass
    before's sun tracking) whose boresight gets within `tolerance_deg` of the
    place (with the Sun up there, if `daylight_only`), else the closest.
    `daily_folders`, `capture_blob`, `camera_setup`
    and `problems` as `place_photo_rows`; `details` gets per place (or coast
    pass) "at" (the centre photo's time), "lat", "lon", "off_boresight_deg"
    (the place's angle off the picture's centre then: 0 for coast),
    "sun_at_place_deg", "moon_at_place_deg" and "moon" (`orbit.moon_phase`),
    or {} if not planned (coast: and none after).

    Raises:
        ValueError: If there are no places, the timing doesn't fit, or (without
            `problems`) the satellite never sees a place.
    """
    if not places and coast_passes < 1:
        msg = "No places given."
        raise ValueError(msg)
    if any(abs(a) > 90 for a in rpy_deg):  # noqa: PLR2004
        msg = f"Attitude {rpy_deg} has an angle over 90°."
        raise ValueError(msg)
    timing = _Timing(setup_lead_sec=setup_lead_sec)
    if settle_sec < setup_lead_sec + timing.min_gap_sec:
        msg = (
            f"Settling must be at least {setup_lead_sec + timing.min_gap_sec:g} s "
            f"with a {setup_lead_sec:g} s setup (the attitude first)."
        )
        raise ValueError(msg)
    if photos < 1 or every_sec < timing.min_gap_sec:
        msg = f"Need 1+ photos at least {timing.min_gap_sec:g} s apart."
        raise ValueError(msg)
    if capture_blob not in CAMERA_CAPTURE_BLOBS:
        msg = f"Unknown camera capture blob {capture_blob!r}."
        raise ValueError(msg)
    filename_format = (
        CAMERA_DAILY_FILENAME_FORMAT if daily_folders else CAMERA_FILENAME_FORMAT
    )
    s = timedelta(seconds=1)
    half = (photos - 1) * every_sec / 2
    lead = (settle_sec + timing.min_gap_sec + half) * s  # mode 5 -> centre photo
    sunlit_after = _sunlit_after(tle, *_ephemeris(tle, start, end, magnetic=False))
    rows: list[tuple[datetime, str, str]] = []
    spots = (
        coastline_spots(
            tle,
            start,
            end,
            rpy_deg=rpy_deg,
            daylight_only=daylight_only,
            max_abs_lat_deg=coast_max_lat_deg,
        )
        if not places
        else []
    )
    after = start
    for place in places or [None] * coast_passes:
        found = _calibration_target(
            tle,
            after + lead,
            end - half * s,
            place,
            spots,
            rpy_deg,
            tolerance_deg,
            daylight_only=daylight_only,
        )
        if isinstance(found, str):
            if problems is None:
                raise ValueError(found)
            problems.append(found)
            if details is not None:
                details.append({})
            if place is None:
                break  # None later either.
            continue
        centre, lat, lon, off_deg = found
        camera_mode, info = _light_note(centre, lat, lon)
        shots = [centre + (k * every_sec - half) * s for k in range(photos)]
        rows += _calibration_pass_rows(
            shots,
            rpy_deg,
            (
                f"coast at ({lat:g}, {lon:g})"
                if place is None
                else f"({lat:g}, {lon:g}) {off_deg:.0f}° off the centre"
            )
            + f" at {format_time(centre)}, {info.pop('note')}",
            camera_mode,
            timing,
            settle_sec,
            filename_format,
            capture_blob,
            camera_setup=camera_setup,
        )
        back = sunlit_after(shots[-1] + setup_lead_sec * s)
        rows.append(
            (back, pointing.SUN_TRACKING_MODE_COMMAND, "Sun tracking, out of eclipse")
        )
        after = back + timing.min_sun_tracking_sec * s
        if problems is not None:
            problems.append("")
        if details is not None:
            details.append(
                {"at": centre, "lat": lat, "lon": lon, "off_boresight_deg": off_deg}
                | info
            )
    out = [
        {"mode": "Single", "tsexec_start": format_time(t), "telecommand": c, "notes": n}
        for t, c, n in sorted(rows, key=lambda r: r[0])
    ]
    if daily_folders:
        out = _add_make_directory_rows(out, timing.min_gap_sec)
    _check_tracking_rows(out, timing.min_gap_sec)
    return out
