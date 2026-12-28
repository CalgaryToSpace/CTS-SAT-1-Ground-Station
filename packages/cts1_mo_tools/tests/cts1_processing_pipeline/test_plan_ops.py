import io
import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import openpyxl
import polars as pl
import pytest
from cts1_mo_tools import cts1_plan_mpi_ops as mpi_ops
from cts1_mo_tools.cts1_processing_pipeline.source_step_2_fetch_satnogs_schedule import (  # noqa: E501
    pipeline as source_step_2_pipeline,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui import plan_ops
from cts1_mo_tools.cts1_processing_pipeline.web_ui.overpasses import Overpass
from cts1_mo_tools.cts1_processing_pipeline.web_ui.plan_ops import (
    PlanOpsStore,
    agenda_counts_str,
    build_pass_agenda,
    check_login,
    downlink_all_rows,
    downlink_ranges,
    downlink_targets,
    format_time,
    missing_chunk_targets,
    parse_places,
    parse_stored_time,
    place_photo_rows,
    region_photo_moon_note,
    region_photo_rows,
    repeats_needed,
    satnogs_downlink_rows,
    satnogs_window_rows,
    table_rows,
    to_tsv,
    to_xlsx,
    to_xlsx_sheets,
    with_info,
)
from cts1_mo_tools.cts1_processing_pipeline.web_ui.plan_ops_page import (
    _mode_updates,  # pyright: ignore[reportPrivateUsage]
    _near_pass,  # pyright: ignore[reportPrivateUsage]
    _pass_info_html,  # pyright: ignore[reportPrivateUsage]
    _pass_stats_html,  # pyright: ignore[reportPrivateUsage]
    _plan_window,  # pyright: ignore[reportPrivateUsage]
    _sheet_columns,  # pyright: ignore[reportPrivateUsage]
    _time_range,  # pyright: ignore[reportPrivateUsage]
    _uplink_pass_aos,  # pyright: ignore[reportPrivateUsage]
    _uplink_pass_los,  # pyright: ignore[reportPrivateUsage]
)
from cts1_mo_tools.cts1_spreadsheet_to_agenda import FIRST_TCMD

from .test_overpasses import TLE, TLE_EPOCH

AOS = datetime(2026, 10, 25, 17, 10, tzinfo=UTC)


def test_store_undoes_your_last_changes_only(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "ops.sqlite")
    assert store.undo("alice") == "Nothing to undo."
    store.add([{"notes": "a"}, {"notes": "b"}], "alice")
    a, b = store.list_commands()
    store.update_fields([(a["id"], "notes", "A")], "alice")
    store.delete([b["id"]], "alice")
    assert store.can_undo("alice")
    assert not store.can_undo("bob")

    rev = store.revision()
    assert store.undo("alice") is None  # The delete...
    assert store.revision() > rev  # (open pages reload)
    assert store.list_commands() == [a | {"notes": "A", "updated_at": ANY}, b]
    assert store.undo("alice") is None  # ...and the edit, row for row.
    assert store.list_commands() == [a, b]

    store.update_fields([(a["id"], "notes", "mine")], "alice")
    store.update_fields([(b["id"], "notes", "theirs")], "bob")
    assert not store.can_undo("alice")
    assert store.undo("alice") == "bob has changed the plan since -- not undoing."
    assert [c["notes"] for c in store.list_commands()] == ["mine", "theirs"]


def test_store_keeps_row_order_until_sorted(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "ops.sqlite")
    t = "2026-12-10 08:00:00"
    store.add([{"notes": "b", "tsexec_start": t}, {"notes": "a"}], "alice")
    _, a = store.list_commands()
    store.add([{"notes": "between", "position": 1.5, "tsexec_start": t}], "alice")
    store.update_fields([(a["id"], "tsexec_start", "2026-12-10 07:00:00")], "bob")
    # Neither an insert nor an edit reorders anything.
    assert [c["notes"] for c in store.list_commands()] == ["b", "between", "a"]

    store.sort([c["id"] for c in store.list_commands()], "bob")
    commands = store.list_commands()
    assert [c["notes"] for c in commands] == ["a", "b", "between"]  # Ties kept.
    assert [c["position"] for c in commands] == [1, 2, 3]


def test_store_orders_an_old_plan_by_time(tmp_path: Path) -> None:
    path = tmp_path / "ops.sqlite"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            "CREATE TABLE commands (id INTEGER PRIMARY KEY, uplink_aos TEXT,"
            " tsexec_start TEXT, notes TEXT);"
            "INSERT INTO commands VALUES (1, 'p', '09:00', 'late'),"
            " (2, 'p', '08:00', 'early');"
        )
    commands = PlanOpsStore(path).list_commands()
    assert [(c["notes"], c["position"]) for c in commands] == [
        ("early", 1),
        ("late", 2),
    ]


def test_resolve_pass_time() -> None:
    aos = datetime(2026, 12, 10, 5, 47, 12, 400_000, tzinfo=UTC)
    los = datetime(2026, 12, 10, 5, 57, 43, 600_000, tzinfo=UTC)
    for text, want in [
        ("LOS", "2026-12-10 05:57:44"),  # Rounded up: never before LOS.
        ("los + 1m", "2026-12-10 05:58:44"),
        ("LOS + 50 seconds", "2026-12-10 05:58:34"),
        ("AOS - 30s", "2026-12-10 05:46:43"),
        ("LOS + 2 min 30 s", "2026-12-10 06:00:14"),
        ("LOS - 1h + 5 min", "2026-12-10 05:02:44"),
        ("2026-12-10 08:00:00", "2026-12-10 08:00:00"),  # Not relative.
        ("", ""),
    ]:
        assert plan_ops.resolve_pass_time(text, aos, los) == want, text
    with pytest.raises(ValueError, match="unknown unit"):
        plan_ops.resolve_pass_time("LOS + 5", aos, los)
    with pytest.raises(ValueError, match="no predicted uplink pass"):
        plan_ops.resolve_pass_time("LOS + 1m", None, None)


def test_store_fills_in_missing_seconds(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "ops.sqlite")
    store.add([{"tsexec_start": "2026-12-10 08:36", "notes": "12:30"}], "alice")
    (cid,) = [c["id"] for c in store.list_commands()]
    store.update_fields([(cid, "tsexec_end", " 2026-12-10 9:05 ")], "bob")
    (c,) = store.list_commands()
    assert c["tsexec_start"] == "2026-12-10 08:36:00"
    assert c["tsexec_end"] == "2026-12-10 9:05:00"
    assert c["notes"] == "12:30"  # Only tsexec columns.


def test_store_round_trip(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "ops.sqlite")
    rev = store.revision()
    store.add([{"telecommand": "CTS1+hello_world()!"}, {}], "alice")
    assert store.revision() == rev + 1
    a, b = store.list_commands()
    assert (a["uplink_aos"], a["repeat"], a["random"]) == (None, "1", "5")

    store.update_fields(
        [(a["id"], "notes", "hi"), (a["id"], "mode", "Interval")], "bob"
    )
    store.move([a["id"]], "2026-10-25 17:10:00", "bob")
    store.delete([b["id"]], "bob")
    (a,) = PlanOpsStore(tmp_path / "ops.sqlite").list_commands()
    assert (a["notes"], a["mode"], a["uplink_aos"], a["updated_by"]) == (
        "hi",
        "Interval",
        "2026-10-25 17:10:00",
        "bob",
    )
    with pytest.raises(ValueError, match="editable"):
        store.update_fields([(a["id"], "id = 0; --", "x")], "eve")


def test_check_login(tmp_path: Path) -> None:
    users = tmp_path / "users.json"
    assert not check_login(users, "alice", "")
    users.write_text(json.dumps({"alice": "s3cret"}))
    assert check_login(users, "alice", "s3cret")
    assert not check_login(users, "alice", "wrong")
    assert not check_login(users, "bob", "s3cret")


def test_training_users_and_plan(tmp_path: Path) -> None:
    users = tmp_path / "users.json"
    users.write_text(
        json.dumps({"alice": "pw1", "tim": {"password": "pw2", "training": True}})
    )
    assert check_login(users, "tim", "pw2")
    assert (
        plan_ops.training_only(users, "alice"),
        plan_ops.training_only(users, "tim"),
    ) == (False, True)
    users.write_text(json.dumps({"tim": {"training": True}}))  # No password.
    with pytest.raises(ValueError, match="password"):
        plan_ops.load_users(users)

    live, training = tmp_path / "live.sqlite", tmp_path / "training.sqlite"
    PlanOpsStore(live).add([{"notes": "real"}], "alice")
    plan_ops.reset_training_plan(live, training)
    practice = PlanOpsStore(training)
    practice.add([{"notes": "practice"}], "tim")
    assert [c["notes"] for c in PlanOpsStore(live).list_commands()] == ["real"]
    assert [c["notes"] for c in practice.list_commands()] == ["real", "practice"]

    rev = practice.revision()
    plan_ops.reset_training_plan(live, training)
    assert practice.revision() > rev  # Open training pages reload.
    assert [c["notes"] for c in practice.list_commands()] == ["real"]
    assert practice.undo("alice") == "Nothing to undo."  # Not the live history.


def test_agenda_counts_str() -> None:
    commands = [
        dict(plan_ops.FIELD_DEFAULTS, telecommand="CTS1+a()!", random="2"),
        dict(
            plan_ops.FIELD_DEFAULTS,
            mode="Interval",
            tsexec_start="2026-10-26 00:50:00",
            tsexec_end="2026-10-26 00:54:00",
            interval="2 min",
            telecommand="CTS1+b()!",
        ),
    ]
    # Actions: the first command, a and b (its 3 executions are one). Distinct
    # TCMDs: the first command, a, and b's 3 executions. Uplink: the first
    # command's 5 copies, a once + 2 random, and b's 3.
    assert agenda_counts_str(commands, AOS) == (
        "2 rows · 3 distinct actions · 5 exec TCMDs · 11 uplink TCMDs"
    )
    assert agenda_counts_str(commands, None) == "2 rows"
    commands[0]["mode"] = "Bogus"
    assert agenda_counts_str(commands, AOS, sep="\n").startswith("2 rows\n? TCMDs")


def test_build_pass_agenda() -> None:
    commands = [
        dict(plan_ops.FIELD_DEFAULTS, telecommand="CTS1+a()!", random="0"),
        dict(
            plan_ops.FIELD_DEFAULTS,
            mode="Interval",
            tsexec_start="2026-10-26 00:50:00",  # past midnight UTC
            tsexec_end="2026-10-26 00:54:00",
            interval="2 min",
            telecommand="CTS1+b()!",
        ),
    ]
    lines = [
        line
        for line in build_pass_agenda(commands, AOS).splitlines()
        # Leave out the require-unique-tssent copies every agenda gets.
        if line.startswith("CTS1+") and not line.startswith(FIRST_TCMD.rstrip("!"))
    ]
    exec_ms = int(datetime(2026, 10, 26, 0, 50, tzinfo=UTC).timestamp() * 1000)
    assert lines[0].startswith("CTS1+a()@tssent=")
    for i, line in enumerate(lines[1:]):
        assert f"@tsexec={exec_ms + i * 120_000}!" in line
    assert len(lines) == 4

    # Days after the pass is fine; before it isn't.
    commands[0]["tsexec_start"] = "2026-10-28 03:00:00"
    late_ms = int(datetime(2026, 10, 28, 3, tzinfo=UTC).timestamp() * 1000)
    assert f"@tsexec={late_ms}!" in build_pass_agenda(commands, AOS)
    commands[0]["tsexec_start"] = "2026-10-20 00:00:00"
    with pytest.raises(ValueError, match="before the uplink pass's AOS"):
        build_pass_agenda(commands, AOS)


def test_parse_agenda() -> None:
    at = "2026-10-26 00:50:00"
    ms = int(parse_stored_time(at).timestamp() * 1000)
    late = f"CTS1+b(x,1)@tssent=2000@tsexec={ms}@resp_fname=out.txt!"
    text = f"""# A comment
{FIRST_TCMD.rstrip("!")}@tssent=1!
{late}  # inline comment
CTS1+c()@tssent=1500!
{late}
CTS1+a()@tssent=1000!
CTS1+d()!
CTS1+d()!
{late}
"""
    rows = plan_ops.parse_agenda(text)
    fields = ("tsexec_start", "telecommand", "resp_fname", "repeat", "random")
    assert [tuple(r[f] for f in fields) for r in rows] == [
        ("0", "CTS1+d()", "", "1", "0"),  # No tssent: each copy runs.
        ("0", "CTS1+d()", "", "1", "0"),
        ("0", "CTS1+a()", "", "1", "0"),  # In tssent order.
        ("0", "CTS1+c()", "", "1", "0"),
        (at, "CTS1+b(x,1)", "out.txt", "1", "2"),
    ]
    # Exported (with new tssents), it's the same commands again.
    assert plan_ops.parse_agenda(build_pass_agenda(rows, AOS)) == rows


@pytest.mark.parametrize(
    "line",
    [
        "hello",
        "CTS1+a()",
        "CTS1+a()@tsexce=1000!",  # Mustn't import as "run at once".
        "CTS1+a()@tsexec=soon!",
        "CTS1+a()@tsexec=9999999999999999999!",
    ],
)
def test_parse_agenda_rejects_unreadable_lines(line: str) -> None:
    with pytest.raises(ValueError, match="Line 2: "):
        plan_ops.parse_agenda(f"CTS1+ok()!\n{line}\n")


def test_downlink_ranges() -> None:
    size, chunk = 100_000, 30_000
    # Small gaps close together share one chunk.
    assert downlink_ranges([(0, 10), (20, 40)], size, chunk) == [(0, 30_000)]
    # A big gap goes down whole in one chunk; one near the end is pulled back inside.
    assert downlink_ranges([(1000, 50_000), (99_990, 100_000)], size, chunk) == [
        (1000, 49_000),
        (70_000, 30_000),
    ]
    # A gap starting inside the previous chunk continues after it.
    assert downlink_ranges([(0, 10), (29_999, 40_000)], size, chunk) == [
        (0, 30_000),
        (30_000, 30_000),
    ]
    # Never downlinked, bigger than a chunk (the 41 kB camera .jpg): whole.
    assert downlink_ranges([(0, 41_160)], 41_160, chunk) == [(0, 41_160)]
    # A file under one chunk goes down whole; a reconfigured chunk size is used.
    assert downlink_ranges([(5, 6)], 1000, chunk) == [(0, 1000)]
    assert downlink_ranges([(0, 25)], size, 10) == [(0, 25)]
    assert downlink_ranges([(0, 5), (50, 52)], size, 10) == [(0, 10), (50, 10)]
    # A gap past the file's end (bad data) can't loop forever.
    assert downlink_ranges([(990, 2000)], 1000, 100) == [(900, 100)]
    with pytest.raises(ValueError, match="positive"):
        downlink_ranges([(0, 1)], size, 0)


def test_missing_chunk_targets() -> None:
    files = pl.DataFrame(
        {
            "file_path": ["a.img", "b.img"],
            "byte_length": [100_000, 10],
            "missing_bytes": [30, 0],
            "segments": [
                '[[0,10,"M",0,0],[10,20,"G",1,1],[20,40,"M",0,0]]',
                '[[0,10,"G",1,1]]',
            ],
        }
    )
    assert missing_chunk_targets(files, 30_000) == ["a.img;0;30000"]
    assert missing_chunk_targets(files, 20) == ["a.img;0;20", "a.img;20;20"]
    assert missing_chunk_targets(files, 5) == ["a.img;0;10", "a.img;20;20"]
    never = pl.DataFrame(
        {
            "file_path": ["c"],
            "byte_length": [50],
            "missing_bytes": [50],
            "segments": [None],
        },
        schema_overrides={"segments": pl.String},
    )
    assert missing_chunk_targets(never, 20) == ["c;0;50"]


def test_downlink_targets() -> None:
    files = pl.DataFrame(
        {
            "file_path": ["small.jpg", "big.mpi", "unsized.img"],
            "file_size": [9000, 100_000, None],
            "byte_length": [9000, 100_000, 500],
            "missing_bytes": [10, 30, 500],
            "segments": [
                '[[0,10,"M",0,0],[10,9000,"G",1,1]]',
                '[[0,99970,"G",1,1],[99970,100000,"M",0,0]]',
                None,
            ],
        }
    )
    # Small files go down whole; a big one, just its missing chunks.
    assert downlink_targets(files, 30_000) == [
        ("small.jpg;0;0", 9000),
        ("big.mpi;70000;30000", 30_000),
        ("unsized.img;0;0", 500),
    ]
    # Small images can be skipped; small other files can't.
    tiny = files.with_columns(pl.lit(700).alias("file_size"))
    assert [t for t, _ in downlink_targets(tiny, 30_000, 800)] == ["big.mpi;0;0"]


def test_repeats_needed() -> None:
    # Many good stations: the minimum. Few or poor ones: more, up to the max.
    assert repeats_needed([0.5] * 20, 150, 3, 10) == 3
    assert repeats_needed([0.5] * 3, 150, 3, 10) == 4
    assert repeats_needed([0.1], 150, 3, 10) == 10
    assert repeats_needed([], 150, 3, 10) == 10  # Nobody listening.
    assert repeats_needed([1.0], 150, 3, 10) == 3


def test_downlink_all_rows() -> None:
    def at(minutes: float) -> datetime:
        return AOS + timedelta(minutes=minutes)

    # Two stations listen 0-10 min, a third joins 2-10 min.
    schedule = [(1, at(0), at(10)), (2, at(0), at(10)), (3, at(2), at(10))]
    scores = {1: 0.9, 2: 0.9, 3: 0.9}
    targets = [("a;0;0", 7500), ("big;0;30000", 30_000), ("b;0;0", 750)]
    rows = downlink_all_rows(
        schedule,
        scores,
        targets,
        at(-5),
        at(9),
        min_stations=3,
        gap_sec=20,
        overhead_sec=5,
    )
    assert [
        (
            r["tsexec_start"],
            r["tsexec_end"],
            r["interval"],
            r["telecommand"].rsplit(",", 1)[1],
        )
        for r in rows
    ] == [
        # Waits for the 3rd station; 3 repeats of 10 + 5 s, then a 20 s gap.
        ("2026-10-25 17:12:00", "2026-10-25 17:12:30", "15 sec", "a;0;0)"),
        ("2026-10-25 17:13:05", "2026-10-25 17:14:35", "45 sec", "big;0;30000)"),
        ("2026-10-25 17:15:40", "2026-10-25 17:15:52", "6 sec", "b;0;0)"),
    ]
    # "big" (3 x 40 s) no longer fits before 9 min, so "b" goes first.
    late = downlink_all_rows(
        schedule,
        scores,
        targets,
        at(7),
        at(9),
        min_stations=3,
        gap_sec=20,
        overhead_sec=5,
    )
    assert [r["telecommand"].rsplit(",", 1)[1] for r in late] == [
        "a;0;0)",
        "b;0;0)",
    ]
    # Poor stations get more repeats, and the first file goes when the most
    # are listening; too few stations, no rows.
    (poor,) = downlink_all_rows(
        schedule,
        {},
        targets[:1],
        at(0),
        at(10),
        min_stations=2,
        gap_sec=20,
        overhead_sec=5,
    )
    assert (poor["tsexec_start"], poor["tsexec_end"]) == (  # 10 x 15 s
        "2026-10-25 17:12:00",
        "2026-10-25 17:14:15",
    )
    assert "notes" not in poor
    assert not downlink_all_rows(
        schedule,
        scores,
        targets,
        at(0),
        at(10),
        min_stations=4,
        gap_sec=20,
        overhead_sec=5,
    )


def test_downlink_file_table() -> None:
    targets = [("a;0;0", 9), ("b;0;9", 9), ("b;9;5", 5), ("c;0;0", 9)]
    rows = [
        {
            "tsexec_start": f"2026-07-01 00:0{minute}:00",
            "tsexec_end": f"2026-07-01 00:0{minute}:{last_sec}",
            "interval": "20 sec",
            "telecommand": plan_ops.BULK_DOWNLINK_COMMAND.format(target=t),
        }
        for t, minute, last_sec in (("b;9;5", 1, "40"), ("a;0;0", 2, "00"))
    ]
    table = plan_ops.downlink_file_table(rows, targets)
    # "b" only partly, "c" not at all.
    assert [tuple(f.values()) for f in table] == [
        ("a", 9, 1, 1, 1, "2026-07-01 00:02:00"),
        ("b", 14, 2, 1, 3, "2026-07-01 00:01:00"),
        ("c", 9, 1, 0, 0, ""),
    ]
    assert plan_ops.downlink_file_table([], []) == []


def test_downlink_all_rows_waits_for_files_to_be_made() -> None:
    def at(minutes: float) -> datetime:
        return AOS + timedelta(minutes=minutes)

    cmd = mpi_ops.CAMERA_CAPTURE_PREFIX
    commands = [
        {"uplink_aos": None, "tsexec_start": format_time(t), "telecommand": c}
        for t, c in [
            (at(5), f"{cmd}c/late.jpg;1)"),
            (at(1), "CTS1+mpi_enable_active_mode(/m/a.mpi)"),
            (at(8), "CTS1+mpi_disable_active_mode()"),
        ]
    ]
    made = plan_ops.file_made_times(
        [*commands, {"uplink_aos": None, "tsexec_start": "", "telecommand": cmd}]
    )
    assert made == {"c/late.jpg": at(5) + timedelta(seconds=25), "m/a.mpi": at(8)}
    schedule = [(1, at(0), at(30))]
    targets = [("c/late.jpg;0;0", 750), ("m/a.mpi;0;0", 750), ("seen;0;0", 750)]
    rows = downlink_all_rows(
        schedule,
        {},
        targets,
        at(0),
        at(30),
        min_stations=1,
        gap_sec=0,
        overhead_sec=5,
        min_repeats=1,
        max_repeats=1,
        made_at=made,
    )
    assert [(r["tsexec_start"], r["telecommand"].rsplit(",", 1)[1]) for r in rows] == [
        ("2026-10-25 17:10:00", "seen;0;0)"),  # Not planned: straight away.
        ("2026-10-25 17:15:25", "c/late.jpg;0;0)"),
        ("2026-10-25 17:18:00", "m/a.mpi;0;0)"),
    ]


def test_check_command_downlink_before_made() -> None:
    made = {"c/x.jpg": AOS + timedelta(minutes=5)}
    downlink = {
        "mode": "Single",
        "uplink_aos": format_time(AOS),
        "telecommand": plan_ops.BULK_DOWNLINK_COMMAND.format(target="c/x.jpg;0;0"),
        "repeat": "1",
        "random": "0",
    }

    def check(start: str) -> str:
        return plan_ops.check_command(downlink | {"tsexec_start": start}, None, made)

    early = "⚠ downlinks c/x.jpg before it's made (2026-10-25 17:15:00Z)"
    assert check(format_time(AOS + timedelta(minutes=1))) == early
    assert check("0") == early  # At uplink.
    assert check(format_time(AOS + timedelta(minutes=5))) == ""
    assert plan_ops.check_command(downlink | {"tsexec_start": "0"}, None) == ""
    # "0" and mistyped times don't break working out when files are made.
    assert (
        plan_ops.file_made_times(
            [
                {"uplink_aos": None, "tsexec_start": t, "telecommand": c}
                for t, c in [("0", "x"), ("soon", "x"), ("", "x")]
            ]
        )
        == {}
    )


def test_downlink_all_rows_fills_best_listening_first() -> None:
    def at(minutes: float) -> datetime:
        return AOS + timedelta(minutes=minutes)

    # Two poor stations 0-5 min; then many good ones 20-21 min.
    schedule = [(1, at(0), at(5)), (2, at(0), at(5))] + [
        (s, at(20), at(21)) for s in range(10, 20)
    ]
    scores = {1: 0.2, 2: 0.2} | dict.fromkeys(range(10, 20), 0.9)
    targets = [("first;0;0", 750), ("second;0;0", 750), ("third;0;0", 750)]
    rows = downlink_all_rows(
        schedule,
        scores,
        targets,
        at(0),
        at(30),
        min_stations=2,
        gap_sec=20,
        overhead_sec=5,
    )
    # 3 x 6 s each, 20 s apart: two fit in the good minute, the third doesn't.
    assert [(r["tsexec_start"], r["telecommand"].rsplit(",", 1)[1]) for r in rows] == [
        ("2026-10-25 17:10:00", "third;0;0)"),
        ("2026-10-25 17:30:00", "first;0;0)"),
        ("2026-10-25 17:30:38", "second;0;0)"),
    ]


def test_downlink_all_rows_repeats_for_peak_listening() -> None:
    def at(minutes: float) -> datetime:
        return AOS + timedelta(minutes=minutes)

    # A poor station, then good ones from 1 min: too late to start the file.
    schedule = [(s, at(1 if s else 0), at(1.5)) for s in range(10)]
    scores = {0: 0.1} | dict.fromkeys(range(1, 10), 0.9)
    (row,) = downlink_all_rows(
        schedule,
        scores,
        [("a;0;0", 7500)],
        at(0),
        at(1.5),
        min_stations=1,
        gap_sec=20,
        overhead_sec=5,
    )
    # Not the 10 the poor one needs: just until the 5th is as the good ones join.
    assert (row["tsexec_start"], row["tsexec_end"]) == (
        "2026-10-25 17:10:00",
        "2026-10-25 17:11:00",
    )


def test_downlink_all_rows_repeats_less_to_fit_more() -> None:
    def rows(min_repeats: int) -> list[tuple[str, str]]:
        return [
            (r["tsexec_start"], r["tsexec_end"])
            for r in downlink_all_rows(
                [(1, AOS, AOS + timedelta(seconds=200))],
                {1: 0.1},
                [("a;0;0", 7500), ("b;0;0", 7500)],
                AOS,
                AOS + timedelta(hours=1),
                min_stations=1,
                gap_sec=20,
                min_repeats=min_repeats,
                overhead_sec=5,
            )
        ]

    # One poor station: 10 repeats of 15 s fit one file, 6 (the most) fit both.
    assert rows(3) == [
        ("2026-10-25 17:10:00", "2026-10-25 17:11:15"),
        ("2026-10-25 17:11:50", "2026-10-25 17:13:05"),
    ]
    # Fewer than the minimum would fit both: one, with all its repeats.
    assert rows(7) == [("2026-10-25 17:10:00", "2026-10-25 17:12:15")]


def test_downlink_all_rows_starts_too_long_once() -> None:
    def at(minutes: float) -> datetime:
        return AOS + timedelta(minutes=minutes)

    # Three stations for just one minute: a 100 kB pass can never be heard whole.
    schedule = [(s, at(0), at(1)) for s in range(3)]
    targets = [("huge;0;100000", 100_000), ("small;0;0", 750)]
    rows = downlink_all_rows(
        schedule, {}, targets, at(0), at(30), min_stations=3, gap_sec=20, overhead_sec=5
    )
    # "huge" started once, in its turn, however far it gets; "small" then no
    # longer fits in the minute.
    assert [
        (r["tsexec_start"], r["tsexec_end"], r["telecommand"].rsplit(",", 1)[1])
        for r in rows
    ] == [
        ("2026-10-25 17:10:00", "2026-10-25 17:10:00", "huge;0;100000)"),
    ]


def test_station_scores(tmp_path: Path) -> None:
    pl.DataFrame(
        {
            "id": [1, 2, 3],
            "ground_station": [10, 20, 30],
            "station_name": ["a", "b", "c"],
            "start": [AOS, AOS, AOS + timedelta(hours=1)],
            "end": [AOS + timedelta(minutes=10)] * 2 + [AOS + timedelta(hours=2)],
        }
    ).write_parquet(tmp_path / "raw_observations.parquet")
    # 200 packets heard by both 1 and 2, 200 more by 1 alone; 3 is alone.
    ids = ["[1,2]"] * 200 + ["[1]"] * 200 + ["[3]"] * 500
    pl.DataFrame(
        {
            "received_at": [AOS + timedelta(seconds=1)] * 400
            + [AOS + timedelta(hours=1, seconds=1)] * 500,
            "observation_ids": ids,
            "csp_crc_valid": [True] * 900,
        }
    ).write_parquet(tmp_path / "everything_decoded.parquet")
    scores = plan_ops.station_scores(tmp_path, since=AOS - timedelta(days=1))
    assert scores.select("ground_station", "score").rows() == [
        (10, 1.0),  # Heard all 200 that 2 did; its solo ones don't count.
        (20, 0.5),  # Heard 200 of the 400 that 1 did.
        (30, None),  # Alone: no way to tell.
    ]


def test_satnogs_rows() -> None:
    windows = [
        (AOS + timedelta(hours=i), AOS + timedelta(hours=i, minutes=9), "2 stations")
        for i in range(2)
    ]
    times_only = satnogs_window_rows(windows)
    assert [(r["mode"], r["tsexec_start"], r["tsexec_end"]) for r in times_only] == [
        ("Interval", "2026-10-25 17:10:00", "2026-10-25 17:19:00"),
        ("Interval", "2026-10-25 18:10:00", "2026-10-25 18:19:00"),
    ]
    assert all("telecommand" not in r for r in times_only)

    rows = satnogs_downlink_rows(windows, "x.mpi;468000;30000")
    assert {r["telecommand"] for r in rows} == {
        "CTS1+exec_blob_from_fs(blobs/bulk_downlink_start_v3.blob,0,x.mpi;468000;30000)"
    }
    assert {r["interval"] for r in rows} == {"50 sec"}  # 30000 B / 750 B/s + 10 s
    assert satnogs_downlink_rows(windows, "x;0;1000", 5)[0]["interval"] == "7 sec"


def test_load_satnogs_windows(tmp_path: Path) -> None:
    with pytest.raises(LookupError, match="source step 2"):
        plan_ops.load_satnogs_windows(tmp_path, AOS, AOS + timedelta(days=1))
    pl.DataFrame(
        {
            "observation_id": [1, 2, 3],
            "ground_station_id": [10, 11, 12],
            "start": [AOS, AOS + timedelta(minutes=5), AOS + timedelta(hours=2)],
            "end": [
                AOS + timedelta(minutes=10),
                AOS + timedelta(minutes=12),
                AOS + timedelta(hours=2, minutes=10),
            ],
            "fetched_at": [AOS] * 3,
            # Edmonton, Ottawa, Paris.
            "station_lat": [53.5, 45.4, 48.9],
            "station_lng": [-113.5, -75.7, 2.35],
        },
        schema=source_step_2_pipeline.SCHEDULE_SCHEMA,
    ).write_parquet(tmp_path / source_step_2_pipeline.OUTPUT_FILENAME)
    windows = plan_ops.load_satnogs_windows(
        tmp_path, AOS + timedelta(minutes=1), AOS + timedelta(hours=2, minutes=5)
    )
    assert windows == [
        (
            AOS + timedelta(minutes=1),
            AOS + timedelta(minutes=12),
            "2 stations",
        ),
        (
            AOS + timedelta(hours=2),
            AOS + timedelta(hours=2, minutes=5),
            "1 station",
        ),
    ]
    table = plan_ops.satnogs_window_table(
        tmp_path, AOS + timedelta(minutes=1), AOS + timedelta(hours=2, minutes=5)
    )
    assert [(r["stations"], r["duration"], r["countries"]) for r in table] == [
        (2, "11m 0s", "Canada (2)"),
        (1, "5m 0s", "France (1)"),
    ]
    assert table[0]["start"] == plan_ops.format_time(AOS + timedelta(minutes=1))


def _checked_tracking_rows(
    rows: list[dict[str, str]], *, setup_each: bool = False
) -> None:
    """A pass's first capture (`setup_each`: every capture) has its setup 10 s
    before, and no other setups; mode 7 and 6 alternate, with 20+ min of
    sun tracking between (the ADCS mode 6-7 hysteresis)."""
    by_time = {r["tsexec_start"]: r["telecommand"] for r in rows}
    captures = [r for r in rows if "camera_capture" in r["telecommand"]]
    assert captures
    first = False
    for r in rows:
        if "control_mode" in r["telecommand"] and r["telecommand"][-4] == "7":
            first = True  # Tracking mode: a new pass.
        if "camera_capture" in r["telecommand"]:
            setup_at = parse_stored_time(r["tsexec_start"]) - timedelta(seconds=10)
            has_setup = by_time.get(format_time(setup_at)) == "CTS1+camera_setup()"
            assert has_setup == (first or setup_each), r
            first = False
    n_setups = sum(r["telecommand"] == "CTS1+camera_setup()" for r in rows)
    passes = sum("control_mode" in r["telecommand"] for r in rows) // 2
    assert n_setups == (len(captures) if setup_each else passes)
    modes = [r["telecommand"][-4] for r in rows if "control_mode" in r["telecommand"]]
    assert modes == ["7", "6"] * (len(modes) // 2)
    mode_times = [
        parse_stored_time(r["tsexec_start"])
        for r in rows
        if "control_mode" in r["telecommand"]
    ]
    for sun, tracking in zip(mode_times[1::2], mode_times[2::2], strict=False):
        assert tracking - sun >= timedelta(minutes=20), (sun, tracking)


def test_region_photo_rows() -> None:
    start = TLE_EPOCH
    rows = region_photo_rows(TLE.to_satkit(), start, start + timedelta(hours=12))
    _checked_tracking_rows(rows)
    assert all(r["tsexec_start"] >= format_time(start) for r in rows)
    targets = [r["telecommand"] for r in rows if "target_reference" in r["telecommand"]]
    assert targets
    for t in targets:  # Altitude field: the layer's height above the equator.
        alt = int(t.rstrip(")").rsplit(",", 1)[1])
        assert 80_000 < alt < 100_000 or 175_000 < alt < 195_000, t
    assert any(r["notes"].startswith("Aim at STEVE") for r in rows) or any(
        r["notes"].startswith("Aim at Aurora") for r in rows
    )
    assert all("camera_capture_v3.blob" in c["telecommand"] for c in captures(rows))
    assert len(captures(rows)) > passes(rows)  # Some passes take several.
    # Night ground (Sun below -12 deg): night mode, even once the satellite's sunlit.
    assert all(c["telecommand"].endswith(";n)") for c in captures(rows))
    with pytest.raises(ValueError, match="at least 20 s with camera_capture_v3"):
        region_photo_rows(TLE.to_satkit(), start, start, every_sec=19)
    with pytest.raises(ValueError, match="at least 65 s with a 45 s setup"):
        region_photo_rows(
            TLE.to_satkit(),
            start,
            start,
            every_sec=60,
            setup_lead_sec=45,
            capture_blob="camera_capture_v2",
        )
    with pytest.raises(ValueError, match="Unknown camera capture blob"):
        region_photo_rows(
            TLE.to_satkit(), start, start + timedelta(hours=12), capture_blob="nope"
        )


def test_region_photo_moon_note() -> None:
    assert region_photo_moon_note([]) == ""

    def photo(lat: float, lon: float) -> dict[str, str]:
        return {
            "telecommand": f"{mpi_ops.camera_capture_prefix('camera_capture_v3')}a;n)",
            "tsexec_start": format_time(datetime(2026, 12, 24, 1, 28, tzinfo=UTC)),
            "notes": f"Photo of Aurora at 110 km below ({lat:.2f}, {lon:.2f})",
        }

    # A full Moon, so up where the Sun's down, and not where it's up.
    night, day = photo(60, -20), photo(-60, 160)
    note = region_photo_moon_note([night, day])
    assert note.startswith("🌕 Moonlit: the Moon is up for 1 of 2 photos (100% lit, ")
    assert "Faint aurora may be hard to see" in note
    assert region_photo_moon_note([day]).startswith("🌑 Dark: ")
    # Up in the afternoon, but a thin crescent: too dim to warn about.
    crescent = photo(0, 0) | {
        "tsexec_start": format_time(datetime(2026, 12, 12, 15, tzinfo=UTC))
    }
    note = region_photo_moon_note([crescent])
    assert "Moonlit" in note
    assert "Faint aurora" not in note
    # Every planned photo's notes say where it's over.
    rows = region_photo_rows(
        TLE.to_satkit(), TLE_EPOCH, TLE_EPOCH + timedelta(hours=12)
    )
    where = [re.search(r"below \(", c["notes"]) for c in captures(rows)]
    assert where
    assert all(where)
    assert "the Moon is" in region_photo_moon_note(rows)


def captures(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in rows if "camera_capture" in r["telecommand"]]


def passes(rows: list[dict[str, str]]) -> int:
    return sum("control_mode" in r["telecommand"] for r in rows) // 2


def test_photo_rows_without_camera_setup() -> None:
    """v3 can go without camera_setup (it sets the camera up itself); v2 can't."""
    start, end = TLE_EPOCH, TLE_EPOCH + timedelta(hours=12)
    tle = TLE.to_satkit()
    rows = region_photo_rows(tle, start, end, camera_setup=False)
    assert captures(rows)
    assert not any(r["telecommand"] == "CTS1+camera_setup()" for r in rows)
    v2 = region_photo_rows(
        tle, start, end, capture_blob="camera_capture_v2", camera_setup=False
    )
    _checked_tracking_rows(v2, setup_each=True)
    rows = place_photo_rows(
        tle, start, end, places=[(53.5, -113.5, 0, 0)], camera_setup=False
    )
    assert len(captures(rows)) == 1
    assert not any(r["telecommand"] == "CTS1+camera_setup()" for r in rows)


def test_region_photo_rows_v2() -> None:
    start = TLE_EPOCH
    rows = region_photo_rows(
        TLE.to_satkit(),
        start,
        start + timedelta(hours=12),
        capture_blob="camera_capture_v2",
    )
    _checked_tracking_rows(rows, setup_each=True)
    assert all("camera_capture_v2.blob" in c["telecommand"] for c in captures(rows))


def test_region_photo_rows_daily_folders() -> None:
    start = TLE_EPOCH
    rows = region_photo_rows(
        TLE.to_satkit(), start, start + timedelta(hours=12), daily_folders=True
    )
    _checked_tracking_rows(rows)
    captures = [r for r in rows if "camera_capture" in r["telecommand"]]
    assert len(captures) > 3
    for c in captures:
        day = c["tsexec_start"][:10]
        assert f",camera/{day}/{day}_" in c["telecommand"], c
    mkdirs = [r for r in rows if "fs_make_directory" in r["telecommand"]]
    days = {c["tsexec_start"][:10] for c in captures}
    assert len(mkdirs) == sum(
        min(3, sum(c["tsexec_start"][:10] == d for c in captures)) for d in days
    )
    by_time = {r["tsexec_start"]: r["telecommand"] for r in rows}
    for m in mkdirs[:3]:  # Each 5 s before a capture into its folder.
        at = parse_stored_time(m["tsexec_start"]) + timedelta(seconds=5)
        folder = m["telecommand"].removeprefix("CTS1+fs_make_directory(")[:-1]
        assert f",{folder}/" in by_time[format_time(at)]


def test_place_photo_rows() -> None:
    start = TLE_EPOCH
    info: list[dict[str, Any]] = []
    rows = place_photo_rows(
        TLE.to_satkit(),
        start,
        start + timedelta(days=1),
        places=[(53.5, -113.5, 0, 60)],
        details=info,
    )
    _checked_tracking_rows(rows)
    assert len(rows) == 5  # Target, mode 7, setup, capture, mode 6.
    assert re.fullmatch(
        r"Photo of \(53\.5, -113\.5\), -?\d+° off-nadir, (day|twilight|night) "
        r"\(Sun -?\d+°\)",
        rows[3]["notes"],
    ), rows[3]["notes"]
    assert rows[0]["telecommand"].startswith(
        "CTS1+adcs_set_tracking_controller_target_reference(-113.50,53.32,"
    )

    def mode_lead(rows: list[dict[str, Any]]) -> float:
        mode, capture = (parse_stored_time(r["tsexec_start"]) for r in rows[1:4:2])
        return (capture - mode).total_seconds()

    assert mode_lead(rows) == 300  # The default.
    assert (
        mode_lead(
            place_photo_rows(
                TLE.to_satkit(),
                start,
                start + timedelta(days=1),
                places=[(53.5, -113.5, 0, 0)],
                mode_lead_sec=60,
            )
        )
        == 60
    )
    # Negative looks back: the same pass, after flying past.
    back = place_photo_rows(
        TLE.to_satkit(),
        start,
        start + timedelta(days=1),
        places=[(53.5, -113.5, 0, -60)],
        details=info,
    )
    _checked_tracking_rows(back)
    # Same pass's closest approach (kept out of the notes): forward before it,
    # back after.
    near = [d["closest"] for d in info]
    assert near[0] == near[1]
    assert near[0] is not None
    assert -90 <= info[0]["sun_at_place_deg"] <= 90
    assert f"Sun {info[0]['sun_at_place_deg']:.0f}°" in rows[3]["notes"]
    assert 0 <= info[0]["satellite_sun"] <= 1
    assert "closest" not in rows[3]["notes"]
    capture = parse_stored_time(rows[3]["tsexec_start"])
    assert capture < near[0][0] < parse_stored_time(back[3]["tsexec_start"])
    assert 0 <= near[0][1] < 60
    # The whole pass's, though planning starts after it (looking back).
    got: list[dict[str, Any]] = []
    place_photo_rows(
        TLE.to_satkit(),
        near[0][0] + timedelta(seconds=30),
        start + timedelta(days=1),
        places=[(53.5, -113.5, 0, -50)],
        mode_lead_sec=15,
        details=got,
    )
    assert got[0]["closest"] == near[0]
    assert "-" in back[3]["notes"].split("° off-nadir")[0].split(", ")[-1]
    assert parse_stored_time(back[3]["tsexec_start"]) > parse_stored_time(
        rows[3]["tsexec_start"]
    )
    setup, capture = place_photo_rows(
        TLE.to_satkit(),
        start,
        start + timedelta(days=1),
        places=[(53.5, -113.5, 0, 0)],
        setup_lead_sec=20,
    )[2:4]
    assert setup["telecommand"] == "CTS1+camera_setup()"
    assert parse_stored_time(capture["tsexec_start"]) - parse_stored_time(
        setup["tsexec_start"]
    ) == timedelta(seconds=20)
    with pytest.raises(ValueError, match="at least 50 s"):
        place_photo_rows(
            TLE.to_satkit(),
            start,
            start + timedelta(days=1),
            places=[(53.5, -113.5, 0, 0)],
            mode_lead_sec=40,
            setup_lead_sec=45,
        )
    with pytest.raises(ValueError, match="never sees"):
        place_photo_rows(
            TLE.to_satkit(),
            start,
            start + timedelta(minutes=5),
            places=[(-53.5, 66.5, 0, 0)],
        )


def test_starts_new_pass() -> None:
    """A capture whose tracking mode would come under 20 min after sun
    tracking resumes joins the pass before (ADCS mode 6-7 hysteresis)."""
    prev = TLE_EPOCH
    sun = prev + timedelta(minutes=10)  # Out of eclipse.
    timing = plan_ops._Timing(mode_lead_sec=60)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]

    def new(at: datetime) -> bool:
        return plan_ops._starts_new_pass(prev, at, lambda _: sun, timing)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]

    assert not new(sun + timedelta(minutes=20, seconds=59))
    assert new(sun + timedelta(minutes=21))


def test_place_photo_rows_several() -> None:
    start = TLE_EPOCH
    places = parse_places("53.5\t-113.5\n\n-33.9, 151.2, 50\n")
    assert places == [(53.5, -113.5, 0), (-33.9, 151.2, 50)]
    assert parse_places("\u221233.9, 151.2") == [(-33.9, 151.2, 0)]
    rows = place_photo_rows(
        TLE.to_satkit(),
        start,
        start + timedelta(days=2),
        places=[(*p, 0) for p in places],
        daily_folders=True,
    )
    _checked_tracking_rows(rows)
    captures = [r for r in rows if "camera_capture" in r["telecommand"]]
    assert len(captures) == 2
    # In order, the second's commands after the first's (else 7 6 wouldn't
    # alternate, checked above); a mkdir before each (under 3 per folder).
    assert [c["notes"].split("),")[0] for c in captures] == [
        "Photo of (53.5, -113.5",
        "Photo of (-33.9, 151.2, 50 m",
    ]
    assert sum("fs_make_directory" in r["telecommand"] for r in rows) == 2
    with pytest.raises(ValueError, match="Line 2"):
        parse_places("1, 2\nlat, lon")
    problems: list[str] = []
    assert parse_places("1, 2\nlat, lon\n95, 0\n3, 4", problems) == [
        (1, 2, 0),
        (3, 4, 0),
    ]
    assert [p.split(" isn't")[0] for p in problems] == ["Line 2", "Line 3"]
    # One unseen place doesn't stop the rest; its reason is kept in its place.
    problems = []
    rows = place_photo_rows(
        TLE.to_satkit(),
        start,
        start + timedelta(hours=1),
        places=[(53.5, -113.5, 0, 0), (-53.5, 66.5, 0, 0), (53.5, -113.5, 0, 0)],
        problems=problems,
    )
    assert len(problems) == 3
    assert sum("camera_capture" in r["telecommand"] for r in rows) == sum(
        not p for p in problems
    )
    assert [bool(p) for p in problems] == [False, False, True], problems
    assert re.search(
        r"Not enough time: closest approach 2\S+ \S+ at \d+°$", problems[2]
    )
    with pytest.raises(ValueError, match="No places"):
        place_photo_rows(TLE.to_satkit(), start, start, places=[])


def test_table_exports() -> None:
    rows = table_rows([{"uplink": "p", "telecommand": "CTS1+a(x;y)", "notes": "a\tb"}])
    assert rows[0][0] == "Uplink pass"
    tsv = to_tsv(rows)
    assert tsv.splitlines()[1].startswith("p\t\t")
    assert '"a\tb"' in tsv  # Quoted, so a tab in a cell doesn't split it.
    sheet = openpyxl.load_workbook(io.BytesIO(to_xlsx(rows))).active
    assert sheet is not None
    assert sheet["F2"].value == "CTS1+a(x;y)"
    assert sheet["F2"].font.name == "Consolas"
    assert sheet["A1"].font.bold

    info = [["Uplink pass AOS", "2026-12-13 06:16:29Z"], ["Notes/Context", "a\nb"]]
    assert to_tsv(with_info(rows, info)).splitlines()[:3] == [
        "Uplink pass AOS\t2026-12-13 06:16:29Z",
        'Notes/Context\t"a',  # Quoted multi-line cell.
        'b"',
    ]
    sheet = openpyxl.load_workbook(io.BytesIO(to_xlsx(rows, info))).active
    assert sheet is not None
    assert sheet["A1"].value == "Uplink pass AOS"
    assert sheet["A1"].font.bold
    assert not sheet["B1"].font.bold
    assert sheet["A3"].value is None  # Blank row between.
    assert sheet["A4"].value == "Uplink pass"
    assert sheet["A4"].font.bold
    assert sheet["F5"].value == "CTS1+a(x;y)"
    assert sheet.freeze_panes is None
    # Info values span the table's columns; a 2-line note gets 2 lines' height.
    assert {str(m) for m in sheet.merged_cells.ranges} == {"B1:J1", "B2:J2"}
    assert sheet.row_dimensions[2].height == 30  # pyright: ignore[reportUnknownMemberType]

    book = openpyxl.load_workbook(
        io.BytesIO(
            to_xlsx_sheets({"Later": (rows, []), "2026-12-13 0616Z": (rows, info)})
        )
    )
    assert book.sheetnames == ["Later", "2026-12-13 0616Z"]
    assert book["Later"]["F2"].value == "CTS1+a(x;y)"
    assert book["2026-12-13 0616Z"]["F5"].value == "CTS1+a(x;y)"
    assert book["2026-12-13 0616Z"].freeze_panes is None


def test_load_incomplete_files(tmp_path: Path) -> None:
    assert plan_ops.load_incomplete_files(tmp_path).is_empty()
    pl.DataFrame(
        {
            # Only the .jpg of an image with both; an .img with a deleted one.
            "file_path": [
                *("a", "b", "never", "empty", "deleted"),
                *("c/x.img", "c/x.jpg", "c/y.img", "c/y.jpg"),
            ],
            "file_size": [1, 1, 9, 0, 9, 9, 8, 9, 8],
            "byte_length": [1, 1] + [None] * 7,
            "missing_bytes": [1, 0] + [None] * 7,
            "segments": ['[[0,1,"M",0,0]]', "[]"] + [None] * 7,
            "listing_status": [
                *(None, None, "listed", "listed", "not_in_latest_listing"),
                *("listed", "listed", "listed", "not_in_latest_listing"),
            ],
            "last_downlinked_at": [AOS, AOS] + [None] * 7,
            "data": [b"", b""] + [None] * 7,
        }
    ).write_parquet(tmp_path / "downlinked_files.parquet")
    files = plan_ops.load_incomplete_files(tmp_path)
    assert files["file_path"].to_list() == ["a", "never", "c/x.jpg", "c/y.img"]


def test_load_deletable_files(tmp_path: Path) -> None:
    assert plan_ops.load_deletable_files(tmp_path, []).is_empty()
    pl.DataFrame(
        {
            "file_path": [
                *("c/ok.jpg", "c/a_ok.jpg", "c/bad_sha.jpg", "c/no_sha.jpg"),
                *("c/partial.jpg", "c/gone.jpg", "c/planned.jpg", None),
            ],
            "file_size": [10, 20, 10, 10, 10, 10, 10, 10],
            "last_downlinked_at": [AOS] * 8,
            "is_complete": [True, True, True, True, False, True, True, True],
            "sha256_verified": [True, True, False, None, None, True, True, True],
            "listing_status": [
                *(None, "listed", "listed", "listed", "listed"),
                *("not_in_latest_listing", "listed", "listed"),
            ],
        }
    ).write_parquet(tmp_path / "downlinked_files.parquet")
    planned = [{"telecommand": "CTS1+fs_delete_file(c/planned.jpg)"}]
    files = plan_ops.load_deletable_files(tmp_path, planned)
    assert files["file_path"].to_list() == ["c/a_ok.jpg", "c/ok.jpg"]
    (row,) = plan_ops.delete_file_rows(["c/ok.jpg"])
    assert row["telecommand"] == "CTS1+fs_delete_file(c/ok.jpg)"
    assert not plan_ops.invalid_fields(plan_ops.FIELD_DEFAULTS | row, None)


def test_load_planned_files(tmp_path: Path) -> None:
    now = AOS + timedelta(days=5)
    cmd = mpi_ops.CAMERA_CAPTURE_PREFIX
    commands = [
        {"uplink_aos": None, "tsexec_start": t, "telecommand": c}
        for t, c in [
            ("2026-10-26 00:00:00", "CTS1+mpi_enable_active_mode(/m/a.mpi)"),
            ("2026-10-26 00:00:00", f"{cmd}c/new.jpg;d)"),
            ("2026-10-26 00:00:01", f"{cmd}c/night.jpg;n)"),
            ("2026-10-26 00:00:00", f"{cmd}c/known.jpg;1)"),  # Step 7 has it.
            ("2026-10-26 00:00:00", "CTS1+mpi_disable_active_mode()"),
            ("2026-10-20 00:00:00", f"{cmd}c/old.jpg;1)"),  # Expired.
            ("2026-11-30 00:00:00", f"{cmd}c/future.jpg;1)"),  # Not run yet.
            ("", f"{cmd}c/later.jpg;1)"),  # Not uplinked.
        ]
    ]
    pl.DataFrame(
        {
            "file_path": ["c/known.jpg", "c/b.jpg", "m/x.mpi", "m/y.mpi"],
            "file_size": [100, 300, 1000, None],
            "byte_length": [None, None, None, 3000],
        }
    ).write_parquet(tmp_path / "downlinked_files.parquet")
    files = plan_ops.load_planned_files(tmp_path, commands, now)
    assert files.select("file_path", "file_size", "listing_status").rows() == [
        ("m/a.mpi", 2000, plan_ops.PLANNED),  # Median of its extension's.
        ("c/new.jpg", 50_000, plan_ops.PLANNED),  # By its capture mode.
        ("c/night.jpg", 15_000, plan_ops.PLANNED),
    ]
    # Asked for whole, however big the guess.
    assert downlink_targets(files, 100) == [
        ("m/a.mpi;0;0", 2000),
        ("c/new.jpg;0;0", 50_000),
        ("c/night.jpg;0;0", 15_000),
    ]
    # No `now`: all of them, run yet or not.
    assert plan_ops.load_planned_files(tmp_path, commands)["file_path"].to_list() == [
        *("m/a.mpi", "c/new.jpg", "c/night.jpg", "c/old.jpg", "c/future.jpg"),
        "c/later.jpg",
    ]
    assert plan_ops.load_planned_files(tmp_path / "none", commands[:1], now)[
        "file_size"
    ].to_list() == [plan_ops.DEFAULT_CHUNK_BYTES]


def test_autopopulate_time_range() -> None:
    assert _time_range("2026-10-25 17:10", "2026-10-25T19:10+01:00") == (
        AOS,
        AOS + timedelta(hours=1),  # An offset is converted, naive is UTC.
    )
    for start, end in [
        ("2026-10-25 17:10", "2026-10-25 17:10"),  # Not after.
        ("2026-10-25 17:10", "2026-11-25 17:10"),  # Over 7 days.
    ]:
        with pytest.raises(ValueError, match="after"):
            _time_range(start, end)
    with pytest.raises(ValueError, match="isoformat"):
        _time_range("soon", "2026-10-25 17:10")


def test_check_command() -> None:
    los = AOS + timedelta(minutes=10)

    def check(tsexec: str, uplink_los: datetime | None = los) -> str:
        command = plan_ops.FIELD_DEFAULTS | {
            "telecommand": "CTS1+hello_world()",
            "tsexec_start": tsexec,
        }
        return plan_ops.check_command(command, uplink_los)

    assert check("2026-10-25 17:19:59") == "⚠ runs before LOS (17:20:00Z)"
    assert check("2026-10-25 17:20:00") == ""  # Right at LOS is fine.
    assert check("") == check("0") == ""  # "Run at once" is deliberate.
    assert check("2026-10-25 17:00:00", None) == ""  # Not on a pass yet.
    assert check("tomorrow-ish", None) == "⚠ unreadable tsexec start"


def test_invalid_fields() -> None:
    ok = plan_ops.FIELD_DEFAULTS | {"telecommand": "CTS1+hello_world()"}
    interval = ok | {
        "mode": "Interval",
        "tsexec_start": "2026-10-25 17:30:00",
        "tsexec_end": "2026-10-25 17:40:00",
        "interval": "30 sec",
        "repeat": "",
        "random": "",
    }

    def bad(command: dict[str, str]) -> set[str]:
        return set(plan_ops.invalid_fields(command, None))

    assert bad(ok) == bad(interval) == set()
    assert bad(ok | {"mode": "Sometimes", "telecommand": " "}) == {
        "mode",
        "telecommand",
    }
    assert bad(ok | {"repeat": "1.5", "random": "-1"}) == {"repeat", "random"}
    assert bad(ok | {"repeat": ""}) == {"repeat"}
    assert bad(ok | {"tsexec_start": "soon"}) == {"tsexec_start"}
    assert bad(interval | {"tsexec_start": "0", "tsexec_end": ""}) == {
        "tsexec_start",
        "tsexec_end",
    }
    assert bad(interval | {"tsexec_end": "2026-10-25 17:00:00"}) == {"tsexec_end"}
    for step in ("", "30", "0 sec", "5 hours"):
        assert bad(interval | {"interval": step}) == {"interval"}


def _pass(aos: str, minutes: int, elevation: float) -> Overpass:
    start = parse_stored_time(aos)
    return Overpass(
        aos=start,
        los=start + timedelta(minutes=minutes),
        max_elevation_at=start + timedelta(minutes=minutes / 2),
        max_elevation_deg=elevation,
        aos_azimuth_deg=0,
        los_azimuth_deg=180,
    )


def test_sheet_columns_uplink_last_for_one_pass() -> None:
    names = [c["name"] for c in _sheet_columns("2026-12-10 05:47:00")]
    assert names[-1] == "uplink"
    assert names[0] == "id"
    for view in ("all", "later", None):
        assert [c["name"] for c in _sheet_columns(view)][1] == "uplink"
    assert sorted(names) == sorted(c["name"] for c in _sheet_columns("all"))


def test_pass_info_labels() -> None:
    p = _pass("2026-12-10 05:47:30", 10, 60)
    info = _pass_info_html("2026-12-10 05:47:00", p)
    assert "2026-12-10 05:47:30Z" in info
    assert ">Wed 23:47<" in info
    assert "LOS</span>05:57:30Z" in info
    assert "max 60°" in info
    assert _pass_info_html("all", None) == "<b>All rows</b>"
    assert "No pass picked" in _pass_info_html(None, None)
    rows = [dict(plan_ops.FIELD_DEFAULTS, telecommand="CTS1+a()!", random="0")]
    assert _pass_stats_html(rows, None) == "<div><b>1</b><span>row</span></div>"
    assert _pass_stats_html(rows, "2026-12-10 05:47:00") == (
        "<div><b>1</b><span>row</span></div>"
        "<div><b>2</b><span>actions</span></div>"
        "<div><b>2</b><span>exec</span></div>"
        "<div><b>6</b><span>uplink</span></div>"
    )


def test_range_near_passes() -> None:
    passes = {
        "a": _pass("2026-12-10 05:47:30", 10, 60),
        "low": _pass("2026-12-10 07:20:00", 5, 2),  # Too low to uplink on.
        "b": _pass("2026-12-10 16:10:20", 8, 40),
    }
    t = parse_stored_time
    assert _near_pass(t("2026-12-10 06:00:00"), passes) == (
        "2 min after the 05:47-05:57Z (Wed 23:47 local) uplink pass (max 60°) ends"
    )
    assert _near_pass(t("2026-12-10 05:50:00"), passes).startswith("During the 05:47")
    assert _near_pass(t("2026-12-10 14:00:00"), passes) == (
        "2 h 10 min before the 16:10-16:18Z (Thu 10:10 local) uplink pass "
        "(max 40°) starts"
    )
    assert _near_pass(t("2026-12-10 14:00:00"), {}) == "no uplink passes predicted"
    assert _near_pass(t("2026-12-10 16:10:00"), passes).startswith(
        "under 1 min before the 16:10-16:18Z (Thu 10:10 local)"
    )
    # + pass: on to the next uplink pass's AOS (minute down), then the next.
    to = _uplink_pass_aos(passes, t("2026-12-10 06:00:00"), forward=True)
    assert to is not None
    assert to == t("2026-12-10 16:10:00")
    assert _uplink_pass_aos(passes, to, forward=True) is None
    # - pass: back past it.
    assert _uplink_pass_aos(passes, to, forward=False) == t("2026-12-10 05:47:00")
    # From's buttons: to an uplink pass's LOS (minute up), skipping the low one.
    frm = _uplink_pass_los(passes, t("2026-12-10 05:00:00"), forward=True)
    assert frm is not None
    assert frm == t("2026-12-10 05:58:00")
    frm = _uplink_pass_los(passes, frm, forward=True)
    assert frm is not None
    assert frm == t("2026-12-10 16:19:00")
    assert _uplink_pass_los(passes, frm, forward=False) == t("2026-12-10 05:58:00")


def test_plan_window_ends_at_next_pass_group() -> None:
    keys = ["2026-12-10 05:47:30", "2026-12-10 07:20:00", "2026-12-10 16:10:20"]
    passes = {k: _pass(k, 10, 40) for k in keys}
    t = parse_stored_time
    # The 07:20 pass is in the same group; the 16:10 one starts the next.
    assert _plan_window(keys[0], passes) == (
        t("2026-12-10 05:58:00"),
        t("2026-12-10 16:10:00"),
    )
    # No pass 6 h on: 24 h after AOS.
    assert _plan_window(keys[2], passes)[1] == t("2026-12-11 16:10:20")


def test_mode_change_blanks_unused_cells() -> None:
    single = {"mode": "Single", "tsexec_end": "", "interval": "", "repeat": "2"}
    stored = {1: single | {"random": "5"}, 2: single | {"random": ""}}
    # To Interval: Repeat and Random blanked; its empty End/Interval get defaults.
    assert set(_mode_updates([(1, "mode", "Interval")], stored)) == {
        (1, "tsexec_end", ""),
        (1, "interval", ""),
        (1, "repeat", ""),
        (1, "random", ""),
    }
    # Back to Single: an emptied Random gets its default, not 0 sends.
    assert set(_mode_updates([(2, "mode", "Single")], stored)) == {
        (2, "tsexec_end", ""),
        (2, "interval", ""),
        (2, "random", "5"),
    }
    assert _mode_updates([(1, "notes", "x")], stored) == []  # Not a Mode edit.


def test_store_pass_notes(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "plan.sqlite")
    revision = store.revision()
    aos = plan_ops.pass_key(datetime(2026, 12, 10, 8, 36, 42, tzinfo=UTC))
    assert aos == "2026-12-10 08:36:00"
    store.set_pass_note(aos, "planner", "ana", "ana")
    store.set_pass_note(aos, "summary", "Beacon check", "bo")
    notes = store.list_pass_notes()[aos]
    assert (notes["planner"], notes["summary"], notes["updated_by"]) == (
        "ana",
        "Beacon check",
        "bo",
    )
    assert store.revision() == revision + 2  # Open pages reload.
    with pytest.raises(ValueError, match="Not a pass note field"):
        store.set_pass_note(aos, "updated_by; DROP TABLE commands", "x", "ana")
    store.set_pass_note(aos, "agenda_lock", "Locked - Ready to Send", "ana")
    assert store.list_pass_notes()[aos]["agenda_lock"] == "Locked - Ready to Send"
    with pytest.raises(ValueError, match="Not an agenda lock value"):
        store.set_pass_note(aos, "agenda_lock", "Locked forever", "ana")


def test_store_locked_agenda(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "plan.sqlite")
    aos, other = "2026-12-10 08:36:00", "2026-12-10 20:00:00"
    store.add([{"uplink_aos": aos, "telecommand": "a"}], "ana")
    store.add([{"uplink_aos": other, "telecommand": "b"}], "ana")
    (a, b) = (c["id"] for c in store.list_commands())
    store.update_fields([(a, "notes", "mine")], "ana")  # For undo, later.
    store.set_pass_note(aos, "agenda_lock", "Locked - Pending Review", "bo")
    before = store.list_commands()
    for write in (
        lambda: store.update_fields([(a, "notes", "x")], "ana"),
        lambda: store.add([{"uplink_aos": aos}], "ana"),
        lambda: store.move([a], other, "ana"),
        lambda: store.move([b], aos, "ana"),  # Into it, too.
        lambda: store.delete([a], "ana"),
        lambda: store.undo("ana"),
        lambda: store.set_pass_note(aos, "summary", "x", "ana"),
    ):
        with pytest.raises(plan_ops.PlanLockedError, match="08:36Z pass"):
            write()
    assert store.list_commands() == before  # Each rolled back.
    store.sort([b, a], "ana")  # Renumbering keeps its agenda: allowed.
    store.update_fields([(b, "notes", "y")], "ana")  # Other passes: allowed.
    store.set_pass_note(aos, "approved_by", "cy", "cy")  # Allowed in review.
    store.set_pass_note(aos, "agenda_lock", "Locked - Ready to Send", "bo")
    store.set_pass_note(aos, "approved_by", "cy", "cy")  # Allowed while waiting...
    store.set_pass_note(aos, "uplinker", "di", "di")
    with pytest.raises(plan_ops.PlanLockedError):
        store.set_pass_note(aos, "planner", "x", "ana")  # ...but not the rest.
    store.set_pass_note(aos, "agenda_lock", "Locked - As Sent", "bo")
    with pytest.raises(plan_ops.PlanLockedError):
        store.set_pass_note(aos, "approved_by", "x", "ana")
    store.set_pass_note(aos, "agenda_lock", "In Design", "bo")
    store.update_fields([(a, "notes", "x")], "ana")
    assert not plan_ops.is_locked("")
    assert plan_ops.is_locked("Locked - As Sent")


def test_store_clear_pass(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "plan.sqlite")
    aos, other = "2026-12-10 08:36:00", "2026-12-10 20:00:00"
    store.add([{"uplink_aos": aos}, {"uplink_aos": aos}, {"uplink_aos": other}], "ana")
    store.set_pass_note(aos, "summary", "x", "ana")
    store.set_pass_note(other, "summary", "y", "ana")
    store.clear_pass(aos, "ana")
    assert [c["uplink_aos"] for c in store.list_commands()] == [other]
    assert list(store.list_pass_notes()) == [other]
    assert store.undo("ana") is None  # Brings back the rows, not the notes.
    assert len(store.list_commands()) == 3
    # A locked agenda, even an empty one, isn't cleared.
    store.set_pass_note(other, "agenda_lock", "Locked - Pending Review", "bo")
    store.set_pass_note(
        "2026-12-11 08:00:00", "agenda_lock", "Locked - Pending Review", "bo"
    )
    for locked in (other, "2026-12-11 08:00:00"):
        with pytest.raises(plan_ops.PlanLockedError):
            store.clear_pass(locked, "ana")
    assert len(store.list_pass_notes()) == 2  # Both kept.


def test_store_adds_agenda_lock_to_old_plan(tmp_path: Path) -> None:
    db = tmp_path / "plan.sqlite"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(
            "CREATE TABLE pass_notes (uplink_aos TEXT PRIMARY KEY, "
            "planner TEXT NOT NULL DEFAULT '', uplinker TEXT NOT NULL DEFAULT '', "
            "approved_by TEXT NOT NULL DEFAULT '', summary TEXT NOT NULL DEFAULT '', "
            "notes TEXT NOT NULL DEFAULT '', updated_by TEXT NOT NULL DEFAULT '', "
            "updated_at TEXT NOT NULL DEFAULT '')"
        )
        conn.execute("INSERT INTO pass_notes (uplink_aos) VALUES ('x')")
    assert PlanOpsStore(db).list_pass_notes()["x"]["agenda_lock"] == ""


def test_pass_notes_comment() -> None:
    notes = {"planner": "ana", "summary": "🪄 Recipe: A\n🪄 Recipe: B"}
    los = AOS + timedelta(minutes=9)
    assert plan_ops.pass_notes_comment(notes, AOS, los, 54.46) == (
        f"# Uplink pass AOS: {plan_ops.format_time(AOS)}Z\n"
        f"# Uplink pass LOS: {plan_ops.format_time(los)}Z\n"
        "# Max elevation: 54.5°\n"
        "# Agenda lock: In Design\n"
        "# Main planner: ana\n"
        "# Uplinker: -\n"
        "# Approved by: -\n"
        "# Summary:\n"
        "#     🪄 Recipe: A\n"
        "#     🪄 Recipe: B\n"
        "# Notes/Context: -\n"
        "\n"
    )


def test_list_directory_rows(tmp_path: Path) -> None:
    pl.DataFrame(
        {
            "directory": ["camera/2026-12"] * 30 + ["", "mpi_data/2026-11"],
            "listing_status": ["listed"] * 31 + ["not_in_latest_listing"],
        }
    ).write_parquet(tmp_path / "satellite_files.parquet")
    entries = plan_ops.load_directory_entries(tmp_path)
    # ./ and ../, plus files and subdirectories; the deleted file's folder
    # is gone with it.
    assert entries == {"": 4, "camera": 3, "camera/2026-12": 32}
    rows = plan_ops.list_directory_rows(entries, page=25)
    assert [r["telecommand"] for r in rows] == [
        "CTS1+fs_list_directory_json(/,0,25)",
        "CTS1+fs_list_directory_json(/,25,25)",  # Spare pages, for new entries.
        "CTS1+fs_list_directory_json(camera,0,25)",
        "CTS1+fs_list_directory_json(camera,25,25)",
        "CTS1+fs_list_directory_json(camera/2026-12,0,25)",
        "CTS1+fs_list_directory_json(camera/2026-12,25,25)",
        "CTS1+fs_list_directory_json(camera/2026-12,50,25)",
    ]
    assert {r["interval"] for r in rows} == {"70 sec"}
    assert all(r["mode"] == "Interval" and "tsexec_start" not in r for r in rows)
    with pytest.raises(ValueError, match="positive"):
        plan_ops.list_directory_rows(entries, page=0)


def test_load_directory_entries_has_never_listed_folders(tmp_path: Path) -> None:
    pl.DataFrame({"directory": ["camera"], "listing_status": ["listed"]}).write_parquet(
        tmp_path / "satellite_files.parquet"
    )
    at = datetime(2026, 12, 26, tzinfo=UTC)
    pl.DataFrame(
        {
            "first_received_at": [at],
            "tcmd_sent_at": [at],
            "is_complete": [True],
            "tcmd_response_text": [
                '{"/camera/./":null,"/camera/../":null,"/camera/a.img":1,'
                '"/camera/2026-12-26/":null}'
            ],
        }
    ).write_parquet(tmp_path / "reassembled_tcmd_responses.parquet")
    assert plan_ops.load_directory_entries(tmp_path) == {
        "": 3,
        "camera": 4,
        "camera/2026-12-26": 2,
    }


def test_pass_url_round_trips() -> None:
    assert plan_ops.pass_url("2026-12-10 16:30:00") == "/plan?aos=2026-12-10T16-30-00Z"
    aos = datetime(2026, 12, 10, 16, 30, tzinfo=UTC)
    assert plan_ops.parse_pass_url_time("2026-12-10T16-30-00Z") == aos
    assert plan_ops.parse_pass_url_time("2026-12-10 16:30:00") == aos  # Older links.
    with pytest.raises(ValueError, match="does not match"):
        plan_ops.parse_pass_url_time("nonsense")


def test_invalid_fields_checks_the_telecommand() -> None:
    ok = plan_ops.FIELD_DEFAULTS | {"telecommand": "CTS1+hello_world()"}

    def bad(command: dict[str, str]) -> dict[str, str]:
        return plan_ops.invalid_fields(command, None)

    assert bad(ok | {"telecommand": "CTS1+adcs_set_run_mode(9)"}) == {
        "telecommand": "arg 0 (run mode: off (0), enabled (1), triggered (2),"
        " or simulation (3)): must be 0 to 3"
    }
    assert set(bad(ok | {"resp_fname": "no spaces"})) == {"resp_fname"}
    long_name = "CTS1+fs_delete_file(" + "x" * 180 + "_{DATE})"
    assert "uplink limit" in bad(ok | {"telecommand": long_name})["telecommand"]
    # Warnings show, but don't mark the field bad.
    risky = ok | {"telecommand": "CTS1+fs_format_storage()"}
    assert bad(risky) == {}
    assert plan_ops.check_command(risky, None) == (
        "⚠ readiness level is RECOVERY_OR_EXPERT"
    )
