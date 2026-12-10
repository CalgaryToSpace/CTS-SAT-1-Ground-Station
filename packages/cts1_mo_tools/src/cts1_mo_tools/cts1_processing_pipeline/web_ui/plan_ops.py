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
    "DB_FILENAME",
    "TRAINING_DB_FILENAME",
    "USERS_FILENAME",
    "PlanOpsStore",
    "build_pass_agenda",
    "check_command",
    "check_login",
    "dark_region_photo_rows",
    "downlink_all_rows",
    "downlink_targets",
    "load_incomplete_files",
    "load_satnogs_schedule",
    "load_satnogs_windows",
    "load_users",
    "missing_chunk_targets",
    "repeats_needed",
    "reset_training_plan",
    "satnogs_downlink_rows",
    "satnogs_window_rows",
    "station_scores",
    "table_rows",
    "to_tsv",
    "to_xlsx",
    "training_only",
]

import csv
import hmac
import io
import json
import math
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
import openpyxl
import polars as pl
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from cts1_mo_tools import cts1_plan_mpi_ops as mpi_ops
from cts1_mo_tools import magcoords as mc
from cts1_mo_tools.cts1_processing_pipeline.file_reassembly import ByteStatus
from cts1_mo_tools.cts1_processing_pipeline.step_3_decode_packets import (
    pipeline as step_3_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_10_list_satellite_files import (
    pipeline as step_10_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_11_reassemble_downlinked_files import (
    pipeline as step_11_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.step_13_fetch_satnogs_schedule import (
    pipeline as step_13_pipeline,
)
from cts1_mo_tools.cts1_satnogs_interval import build_coverage_windows
from cts1_mo_tools.cts1_spreadsheet_to_agenda import (
    build_agenda,
    build_summary_comment,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from pathlib import Path

    import satkit as sk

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
"""

UNDO_DEPTH: Final = 20


def _now() -> str:
    return datetime.now(UTC).strftime(TIME_FORMAT)


def format_time(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime(TIME_FORMAT)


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
            yield conn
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
            conn.execute("DELETE FROM commands")
            for row in json.loads(last["commands"]):
                conn.execute(
                    f"INSERT INTO commands ({', '.join(row)}) "  # noqa: S608 -- our own columns
                    f"VALUES ({', '.join('?' * len(row))})",
                    tuple(row.values()),
                )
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
    """A stored tsexec as `cts1_spreadsheet_to_agenda` takes it: a time of
    day within 24 h after the pass start, or "0" for "at once".
    """
    if not text.strip() or text.strip() in {"0", "past"}:
        return "0"
    dt = parse_stored_time(text)
    # The spreadsheet format only has times of day, rolled over past midnight.
    if not pass_start <= dt < pass_start + timedelta(days=1):
        msg = f"{label} {text} isn't within 24 h after the uplink pass's AOS."
        raise ValueError(msg)
    return dt.strftime("%H:%M:%S")


def check_command(command: dict[str, Any], uplink_los: datetime | None) -> str:
    """A warning for a command that would run before its uplink pass's LOS
    (so before it's even been uplinked), or with an unreadable tsexec;
    "" if none. A blank or "0" tsexec (run at once) is deliberate.
    """
    text = command["tsexec_start"].strip()
    if text in {"", "0", "past"}:
        return ""
    try:
        tsexec = parse_stored_time(text)
    except ValueError:
        return "⚠ unreadable tsexec start"
    if uplink_los is not None and tsexec < uplink_los:
        return f"⚠ runs before LOS ({uplink_los:%H:%M:%S}Z)"
    return ""


def build_pass_agenda(commands: list[dict[str, Any]], pass_aos: datetime) -> str:
    """The agenda file text for one pass's commands, as
    `cts1_spreadsheet_to_agenda` would write it from the same spreadsheet.

    Raises:
        ValueError: On a command the agenda can't be built with.
    """
    rows = [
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
    if not rows:
        return ""
    agenda = build_agenda(pass_aos, rows)
    return build_summary_comment(rows) + "\n\n" + "\n".join(agenda) + "\n"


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


def to_xlsx(rows: list[list[str]]) -> bytes:
    """An .xlsx of `rows` (the first one a bold header), in a monospaced font."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Plan"
    for row in rows:
        sheet.append(row)
    for cell in (c for row in sheet.iter_rows() for c in row):
        cell.font = Font(name="Consolas", bold=cell.row == 1)
    for i, column in enumerate(zip(*rows, strict=True), start=1):
        width = min(max(len(v) for v in column) + 2, 100)
        sheet.column_dimensions[get_column_letter(i)].width = width
    sheet.freeze_panes = "A2"
    out = io.BytesIO()
    workbook.save(out)
    return out.getvalue()


# ---------------------------------------------------------------------
# Auto-populate generators
# ---------------------------------------------------------------------

BULK_DOWNLINK_COMMAND: Final = (
    "CTS1+exec_blob_from_fs(blobs/bulk_downlink_start_v3.blob,0,{target})"
)
"""`target` is "<path>;<start_offset>;<length>"."""

DEFAULT_CHUNK_BYTES: Final = 30_000
"""How much a missing-chunk downlink sends, unless reconfigured."""

DOWNLINK_BYTES_PER_SEC: Final = 750
"""Bulk downlink rate."""

DOWNLINK_OVERHEAD_SEC: Final = 5
"""Each downlink's time on top of sending its bytes (running the command,
its response)."""


def downlink_interval_sec(length: int) -> int:
    """How long a downlink of `length` bytes takes: when it can be repeated."""
    return math.ceil(length / DOWNLINK_BYTES_PER_SEC) + DOWNLINK_OVERHEAD_SEC


CAMERA_SETUP_COMMAND: Final = "CTS1+camera_setup()"
CAMERA_FILENAME_FORMAT: Final = (
    "camera/%Y-%m/%Y-%m-%d_%H%M%SZ.jpg"  # As cts1_plan_mpi_ops.
)


def load_incomplete_files(data_dir: Path) -> pl.DataFrame:
    """Step 11's files not yet fully downlinked -- partly, or (if the
    satellite has told their size) not at all -- leaving out ones most
    likely deleted since, and camera .img files with a .jpg of them (that one's
    smaller); most recently downlinked first.
    """
    path = data_dir / step_11_pipeline.DOWNLINKED_FILES_OUTPUT_FILENAME
    schema = {
        "file_path": pl.String,
        "file_size": pl.Int64,
        "byte_length": pl.Int64,
        "missing_bytes": pl.Int64,
        "segments": pl.String,  # null if never downlinked
        "listing_status": pl.String,
        "last_downlinked_at": pl.Datetime("us", "UTC"),
    }
    if not path.exists():
        return pl.DataFrame(schema=schema)
    files = pl.read_parquet(path, columns=list(schema))
    kept = pl.col("listing_status").ne_missing(
        step_10_pipeline.ListingStatus.NOT_IN_LATEST_LISTING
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


def downlink_ranges(
    missing: list[tuple[int, int]], file_size: int, chunk_bytes: int
) -> list[tuple[int, int]]:
    """`(start, length)` chunks of `chunk_bytes` (or the whole file, if it's
    smaller) covering every `(start, end)` missing range -- so neighbouring
    small gaps share a chunk, and big ones are split into several.
    """
    if chunk_bytes <= 0:
        msg = f"Chunk size must be positive, not {chunk_bytes}."
        raise ValueError(msg)
    chunks: list[tuple[int, int]] = []
    covered = 0  # Everything before this is in a chunk already.
    for gap_start, gap_end in sorted(missing):
        gap_end = min(gap_end, file_size)  # noqa: PLW2901 -- else it never ends.
        pos = max(gap_start, covered)
        while pos < gap_end:
            start = max(0, min(pos, file_size - chunk_bytes))  # Fit inside the file.
            chunks.append((start, min(chunk_bytes, file_size)))
            covered = pos = start + chunk_bytes
    return chunks


def missing_chunk_targets(files: pl.DataFrame, chunk_bytes: int) -> list[str]:
    """Bulk downlink targets ("<path>;<start>;<length>") covering each
    (partly downlinked) file's missing bytes, from step 11's
    `downlinked_files` rows, in row order.
    """
    targets: list[str] = []
    for row in files.filter(pl.col("missing_bytes") > 0).iter_rows(named=True):
        missing = (
            [(0, row["byte_length"])]  # Never downlinked.
            if row["segments"] is None
            else [
                (s.start, s.end)
                for s in step_11_pipeline.decode_segments(row["segments"])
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
    at most `chunk_bytes`, else `missing_chunk_targets`' chunks of it --
    leaving out .img/.jpg files under `min_image_bytes`.
    """
    targets: list[tuple[str, int]] = []
    for row in files.iter_rows(named=True):
        size = row["file_size"] or row["byte_length"]  # The satellite's, if told.
        if size < min_image_bytes and row["file_path"].endswith((".img", ".jpg")):
            continue
        if size <= chunk_bytes:
            targets.append((f"{row['file_path']};0;0", size))
        else:
            targets.extend(
                (target, int(target.rsplit(";", 1)[1]))
                for target in missing_chunk_targets(pl.DataFrame([row]), chunk_bytes)
            )
    return targets


def _read_satnogs_schedule(data_dir: Path) -> pl.DataFrame:
    """Step 13's schedule.

    Raises:
        LookupError: If step 13 hasn't fetched it yet.
    """
    path = data_dir / step_13_pipeline.OUTPUT_FILENAME
    if not path.exists():
        msg = f"No SatNOGS schedule yet -- run step 13 (it writes {path.name})."
        raise LookupError(msg)
    return pl.read_parquet(path)


def load_satnogs_schedule(data_dir: Path) -> list[tuple[int, datetime, datetime]]:
    """`(station_id, start, end)` of each scheduled SatNOGS observation.

    Raises:
        LookupError: If step 13 hasn't fetched the schedule yet.
    """
    return list(
        _read_satnogs_schedule(data_dir)
        .select("ground_station_id", "start", "end")
        .iter_rows()
    )


def load_satnogs_windows(
    data_dir: Path, start: datetime, end: datetime
) -> list[tuple[datetime, datetime, str]]:
    """`(start, end, note)` of each time SatNOGS stations are scheduled to
    listen between `start` and `end`, clipped to them, from step 13's
    schedule.

    Raises:
        LookupError: If step 13 hasn't fetched the schedule yet.
    """
    observations = [
        {
            "start": r["start"].isoformat(),
            "end": r["end"].isoformat(),
            "ground_station": r["ground_station_id"],
            "id": r["observation_id"],
        }
        for r in _read_satnogs_schedule(data_dir).iter_rows(named=True)
    ]
    return [
        (max(w.start, start), min(w.end, end), f"{w.station_count} station(s)")
        for w in build_coverage_windows(observations)
        if w.end > start and w.start < end
    ]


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
    windows: list[tuple[datetime, datetime, str]], target: str
) -> list[dict[str, Any]]:
    """`satnogs_window_rows`, each downlinking `target` ("<path>;<start>;
    <length>") over and over (for SatNOGS's lossy reception), as often as
    `downlink_interval_sec` lets one downlink finish before the next.
    """
    length = int(target.rsplit(";", 1)[1])
    interval = f"{downlink_interval_sec(length)} sec"
    return [
        row
        | {
            "interval": interval,
            "telecommand": BULK_DOWNLINK_COMMAND.format(target=target),
            "notes": f"Downlink {target} during {row['notes']}",
        }
        for row in satnogs_window_rows(windows)
    ]


STATION_SCORE_HISTORY: Final = timedelta(days=30)
"""How far back `station_scores` looks: stations change."""

MIN_SCORED_PACKETS: Final = 100
"""A station whose observations the network heard fewer packets in has no
score yet -- it's planned as `UNSCORED_STATION_SCORE`."""

UNSCORED_STATION_SCORE: Final = 0.05

BULK_PACKET_BYTES: Final = 195
"""Bulk-downlink data per packet."""

MISSED_PACKETS_TARGET: Final = 0.05
"""`repeats_needed` aims for fewer expected packets of a downlink missed by
every station on every repeat."""


def station_scores(data_dir: Path, since: datetime | None = None) -> pl.DataFrame:
    """Each SatNOGS station's score: of the distinct packets other stations
    heard during its observations (since `since`, default
    `STATION_SCORE_HISTORY` ago), the share it heard too -- its chance of
    hearing any one packet sent, as no station alone can tell. Best first;
    null where others heard under `MIN_SCORED_PACKETS`.
    """
    since = since or datetime.now(UTC) - STATION_SCORE_HISTORY
    observations = (
        pl.scan_parquet(data_dir / "raw_observations.parquet")
        .filter(pl.col("end") >= since)
        .select("id", "ground_station", "station_name", "start", "end")
        .collect()
    )
    packets = (
        pl.scan_parquet(data_dir / step_3_pipeline.OUTPUT_FILENAME)
        .filter(pl.col("csp_crc_valid"), pl.col("received_at") >= since)
        .select("received_at", "observation_ids")
        .collect()
    )
    heard_at = np.sort(packets["received_at"].dt.epoch("us").to_numpy())
    got = (
        packets.select(id=pl.col("observation_ids").str.json_decode(pl.List(pl.Int64)))
        .with_columns(solo=pl.col("id").list.len() == 1)
        .explode("id", empty_as_null=False)
        .group_by("id")
        .agg(got=pl.len(), solo=pl.col("solo").sum())
    )
    return (
        observations.with_columns(
            heard=pl.Series(
                np.searchsorted(
                    heard_at, observations["end"].dt.epoch("us"), side="right"
                )
                - np.searchsorted(
                    heard_at, observations["start"].dt.epoch("us"), side="left"
                )
            )
        )
        .join(got, on="id", how="left")
        .fill_null(0)
        .group_by("ground_station")
        .agg(
            pl.col("station_name").last(),
            observations=pl.len(),
            # Leaving out the packets only it heard.
            heard=(pl.col("heard") - pl.col("solo")).sum(),
            got=(pl.col("got") - pl.col("solo")).sum(),
        )
        .with_columns(
            score=pl.when(pl.col("heard") >= MIN_SCORED_PACKETS).then(
                (pl.col("got") / pl.col("heard")).clip(0, 1)
            )
        )
        .sort("score", "heard", descending=True, nulls_last=True)
    )


def repeats_needed(
    scores: Iterable[float], packets: int, min_repeats: int, max_repeats: int
) -> int:
    """How many times to downlink `packets` packets for stations with
    `scores` listening, so fewer than `MISSED_PACKETS_TARGET` are expected to
    be missed by them all every time -- if each station hears each packet by
    its own chance -- but within `[min_repeats, max_repeats]`.
    """
    missed = math.prod(1 - s for s in scores)  # One packet, one repeat.
    if missed >= 1:
        return max_repeats
    if missed <= 0:
        return min_repeats
    needed = math.ceil(math.log(MISSED_PACKETS_TARGET / packets) / math.log(missed))
    return min(max_repeats, max(min_repeats, needed))


def _ceil_second(t: datetime) -> datetime:
    whole = t.replace(microsecond=0)
    return whole if whole == t else whole + timedelta(seconds=1)


def downlink_all_rows(  # noqa: PLR0913
    schedule: list[tuple[int, datetime, datetime]],
    scores: dict[int, float],
    targets: list[tuple[str, int]],
    start: datetime,
    end: datetime,
    *,
    min_stations: int,
    gap_sec: int,
    min_repeats: int = 3,
    max_repeats: int = 10,
) -> list[dict[str, Any]]:
    """An Interval row per bulk downlink `(target, bytes it sends)`, as
    `downlink_targets` gives them,
    one after another between `start` and `end`, `gap_sec` apart, each only
    while at least `min_stations` of `schedule`'s `(station_id, start, end)`
    observations are listening throughout, and repeated as often as
    `repeats_needed` says for the stations listening (by their `scores`).
    A target that doesn't fit before the listening drops makes way for the
    next one that does; targets that never fit are left out.
    """
    events = sorted({_ceil_second(t) for _, a, b in schedule for t in (a, b)})
    queue = list(targets)
    rows: list[dict[str, Any]] = []
    t = _ceil_second(start)
    while queue and t < end:
        listening = [s for s, a, b in schedule if a <= t < b]
        for target, length in queue if len(listening) >= min_stations else []:  # noqa: B007 -- used after the break
            interval = downlink_interval_sec(length)
            # shortcut: repeats are for the stations listening at the start,
            # some of whom may stop sooner; fine while min_stations is high.
            repeats = repeats_needed(
                (scores.get(s, UNSCORED_STATION_SCORE) for s in listening),
                math.ceil(length / BULK_PACKET_BYTES),
                min_repeats,
                max_repeats,
            )
            done = t + timedelta(seconds=repeats * interval)
            staying = sum(1 for _, a, b in schedule if a <= t and done <= b)
            if done <= end and staying >= min_stations:
                break
        else:  # Nothing fits now: wait for the stations listening to change.
            t = next((e for e in events if e > t), end)
            continue
        rows.append(
            {
                "mode": "Interval",
                "tsexec_start": format_time(t),
                "tsexec_end": format_time(done - timedelta(seconds=interval)),
                "interval": f"{interval} sec",
                "telecommand": BULK_DOWNLINK_COMMAND.format(target=target),
                "repeat": "",
                "random": "",
            }
        )
        queue.remove((target, length))
        t = done + timedelta(seconds=gap_sec)
    return rows


def _parse_range(text: str | None) -> tuple[float, float] | None:
    """`"<a> to <b>"`, ascending; None for a blank one (anywhere)."""
    if not text or not text.strip():
        return None
    return tuple(sorted(mpi_ops._split_range(text)))  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportReturnType]


def dark_region_photo_rows(  # noqa: PLR0913
    tle: sk.TLE,
    start: datetime,
    end: datetime,
    *,
    latitude_range: str | None,
    longitude_range: str | None,
    every_sec: float,
    eclipse_start: Literal["penumbra", "umbra"] = "penumbra",
    setup_lead_sec: float = 30,
) -> list[dict[str, Any]]:
    """A capture every `every_sec` while the satellite's over the region (by
    geographic latitude/longitude) in Earth's shadow -- from `eclipse_start`
    -- between `start` and `end`, each with its own `camera_setup`,
    `setup_lead_sec` before it, and the camera mode for its lighting.
    """
    step = timedelta(seconds=mpi_ops.TIME_STEP_SEC)
    times = [start + i * step for i in range(int((end - start) / step) + 1)]
    eph = mpi_ops.propagate(
        tle,
        times,
        mc.IgrfModel.at_year(start.year),
        mag_step_samples=mpi_ops.MAG_STEP_SAMPLES,
    )
    dark: list[mpi_ops.Lighting] = (
        ["umbra"] if eclipse_start == "umbra" else ["umbra", "penumbra"]
    )
    lighting = mpi_ops.classify_lighting(eph.sun_fraction)
    mask = np.isin(lighting, dark)
    for values, bounds in (
        (eph.latitude_deg, _parse_range(latitude_range)),
        (eph.longitude_deg, _parse_range(longitude_range)),
    ):
        if bounds is not None:
            mask &= (values >= bounds[0]) & (values <= bounds[1])
    rows: list[dict[str, Any]] = []
    for enter, exit_ in mpi_ops._mask_to_intervals(mask, times):  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        t = enter
        while t <= exit_:
            location = t.strftime(CAMERA_FILENAME_FORMAT)
            mode = mpi_ops.CAMERA_AUTO_MODE[lighting[times.index(t)]]
            rows.extend(
                (
                    {
                        "mode": "Single",
                        "tsexec_start": format_time(
                            t - timedelta(seconds=setup_lead_sec)
                        ),
                        "telecommand": CAMERA_SETUP_COMMAND,
                        "notes": f"Set up camera for {location}",
                    },
                    {
                        "mode": "Single",
                        "tsexec_start": format_time(t),
                        "telecommand": f"{mpi_ops.CAMERA_CAPTURE_PREFIX}"
                        f"{location};{mode})",
                        "notes": "Picture over dark region",
                    },
                )
            )
            t += timedelta(seconds=every_sec)
    return rows
