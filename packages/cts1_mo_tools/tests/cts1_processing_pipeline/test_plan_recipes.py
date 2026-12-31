from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cts1_mo_tools.cts1_processing_pipeline.web_ui import plan_ops, plan_recipes
from cts1_mo_tools.cts1_processing_pipeline.web_ui.plan_ops import PlanOpsStore

AOS = datetime(2026, 12, 31, 23, 50, 0, tzinfo=UTC)
LOS = datetime(2026, 12, 31, 23, 59, 30, 500_000, tzinfo=UTC)


def test_recipe_rows_resolve_times_and_placeholders() -> None:
    recipe = {
        "name": "t",
        "notes": "",
        "rows": [
            {"tsexec_start": "0", "telecommand": "CTS1+a({prev_month})"},
            {"tsexec_start": "LOS + 50s", "telecommand": "CTS1+b({tsexec:%Y-%m})"},
            {"mode": "Interval", "telecommand": "CTS1+c({tle_params})"},
        ],
    }
    a, b, c = plan_recipes.recipe_rows(
        recipe, AOS, LOS, shift_sec=60, tle_params=lambda: "1,2"
    )
    assert (a["tsexec_start"], a["telecommand"]) == ("0", "CTS1+a(2026-11)")
    # LOS + 50 s, rounded up, + the 1 min shift: past midnight, into 2027.
    assert (b["tsexec_start"], b["telecommand"]) == (
        "2027-01-01 00:01:21",
        "CTS1+b(2027-01)",
    )
    assert (c["mode"], c["tsexec_start"], c["telecommand"]) == (
        "Interval",
        "",
        "CTS1+c(1,2)",
    )
    assert a["repeat"] == "1"  # Unset fields get the sheet's defaults.


def test_builtin_recipes_all_resolve() -> None:
    for recipe in plan_recipes.BUILTIN_RECIPES:
        rows = plan_recipes.recipe_rows(recipe, AOS, LOS, tle_params=lambda: "x")
        assert rows, recipe["name"]
        assert not any("{" in r["telecommand"] for r in rows), recipe["name"]
    with pytest.raises(ValueError, match="no predicted uplink pass"):
        plan_recipes.recipe_rows(
            plan_recipes.BUILTIN_RECIPES[0], None, None, tle_params=lambda: "x"
        )


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "LOS + 0s"),
        (50, "LOS + 50s"),
        (-30, "LOS - 30s"),
        (34610, "LOS + 9h 36m 50s"),
    ],
)
def test_format_los_offset_round_trips(seconds: int, text: str) -> None:
    los = datetime(2026, 12, 10, 7, 32, 12, tzinfo=UTC)
    t = los + timedelta(seconds=seconds)
    assert plan_recipes.format_los_offset(t, los) == text
    assert plan_ops.resolve_pass_time(text, None, los) == plan_ops.format_time(t)


def test_store_saves_recipes(tmp_path: Path) -> None:
    store = PlanOpsStore(tmp_path / "ops.sqlite")
    rows = [{"tsexec_start": "LOS + 1m", "telecommand": "CTS1+x()"}]
    store.save_recipe("b", "", rows, "alice")
    store.save_recipe("A", "first", rows, "alice")
    store.save_recipe("A", "second", rows, "bob")  # Replaces it.
    assert [(r["name"], r["notes"], r["updated_by"]) for r in store.list_recipes()] == [
        ("A", "second", "bob"),
        ("b", "", "alice"),
    ]
    assert store.list_recipes()[0]["rows"] == rows
    store.delete_recipe("A")
    assert [r["name"] for r in store.list_recipes()] == ["b"]
    assert not store.can_undo("alice")  # Recipes aren't plan changes.


def test_interval_rows_name_the_mpi_file_of_their_placeholders_at() -> None:
    recipe = next(
        r for r in plan_recipes.BUILTIN_RECIPES if r["name"].startswith("MPI ops")
    )
    rows = plan_recipes.recipe_rows(recipe, AOS, LOS, shift_sec=60, tle_params=str)
    # LOS + 9m, rounded up, + the 1 min shift.
    file = "mpi_data/2027-01/2027-01-01_000931Z.mpi"
    enable, analyze, downlink = (
        next(r for r in rows if part in r["telecommand"])
        for part in ("mpi_enable_active_mode", "analyze_mpi_data", "bulk_downlink")
    )
    assert enable["telecommand"] == f"CTS1+mpi_enable_active_mode({file})"
    # It settles at the first commanded angles before recording.
    hold = next(r for r in rows if "commanded_attitude_angles" in r["telecommand"])
    settle = plan_ops.parse_stored_time(
        enable["tsexec_start"]
    ) - plan_ops.parse_stored_time(hold["tsexec_start"])
    assert settle.total_seconds() == plan_ops.ADCS_SETTLE_SEC
    assert analyze["telecommand"].endswith(f",0,{file})")
    assert downlink["telecommand"].endswith(f",0,{file};0;0)")
    for r in (analyze, downlink):
        assert (r["mode"], r["tsexec_start"], r["tsexec_end"], r["interval"]) == (
            "Interval",
            "",
            "",
            "",
        )
