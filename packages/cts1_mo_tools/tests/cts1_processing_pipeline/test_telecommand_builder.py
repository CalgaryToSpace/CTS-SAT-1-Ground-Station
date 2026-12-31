from datetime import UTC, datetime
from functools import partial

import pytest
from cts1_mo_tools.blob_spec import compose_args, find, parse_args, usage
from cts1_mo_tools.cts1_processing_pipeline.web_ui import plan_ops
from cts1_mo_tools.cts1_processing_pipeline.web_ui import telecommand_builder as b
from cts1_mo_tools.telecommand_spec import TELECOMMANDS


def _arg(name: str, index: int = 0):  # noqa: ANN202
    return TELECOMMANDS[name].args[index]


def test_picklists() -> None:
    eps = b.arg_picklist("eps_set_channel_enabled", 0, _arg("eps_set_channel_enabled"))
    assert eps is not None
    assert "mpi_5v" in eps[0]
    assert not eps[1]
    assert b.arg_picklist("adcs_set_run_mode", 0, _arg("adcs_set_run_mode")) == (
        ["0", "1", "2", "3"],
        False,
    )
    blobs = b.arg_picklist("exec_blob_from_fs", 0, _arg("exec_blob_from_fs"))
    assert blobs is not None
    assert "blobs/recover_i2c_v1.blob" in blobs[0]
    assert blobs[1]  # Other blobs can be typed in.
    config = b.arg_picklist("config_set_int_var", 0, _arg("config_set_int_var"))
    assert config is not None
    assert "COMMS_beacon_interval_ms" in config[0]
    assert b.arg_picklist("set_system_time", 0, _arg("set_system_time")) is None


def test_config_badges() -> None:
    badges = b.config_badges()
    assert badges["COMMS_beacon_interval_ms"] == "default: 20000"
    assert badges["TCMD_active_agenda_filename"] == "default: default_tcmd_agenda.txt"
    # The page puts these in one lookup, in a quoted HTML attribute.
    assert badges.keys().isdisjoint(b.readiness_badges())
    assert not any(q in text for text in badges.values() for q in "'\"")


def test_hints() -> None:
    assert b.arg_hint(_arg("ant_deploy_antenna", 2)) == "unsigned integer, 0 to 255"
    assert b.arg_hint(_arg("adcs_erase_sd_file_by_checksum")) == (
        "hex bytes, exactly 2 bytes"
    )
    assert b.arg_hint(_arg("camera_capture")) == ""  # Shown only when broken.
    assert usage("blobs/recover_i2c_v1.blob") == (
        "bus;mode=INFO_ONLY|ENSURE_RECOVERED|FORCE_RECOVER|FORCE_BUS_CLEAR"
    )
    assert usage("blobs/extended_beacon_v6.blob") == (
        "repeat_interval_ms[;history_count][;mpi_interval_ms=N]"
    )


def test_build_row() -> None:
    los = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)
    build = partial(b.build_row, resp_fname="", notes="hi", aos=None, los=los)
    row = build("eps_set_channel_enabled", [" mpi_5v", "1"], tsexec_start="LOS + 1m")
    assert row["telecommand"] == "CTS1+eps_set_channel_enabled(mpi_5v,1)"
    assert row["tsexec_start"] == "2026-12-16 10:01:00"
    assert row["notes"] == "hi"
    with pytest.raises(ValueError, match="must be 0 to 3"):
        build("adcs_set_run_mode", ["7"], tsexec_start="")
    with pytest.raises(ValueError, match="runs before LOS"):
        build("hello_world", [], tsexec_start="LOS - 1m")


def test_readiness_badges() -> None:
    badges = b.readiness_badges()
    assert badges["fs_format_storage"] == "expert"
    assert badges["stm32_internal_flash_bank_erase"] == "high risk"
    assert "hello_world" not in badges
    assert "exec_blob_from_fs" not in badges  # As the validator.


def test_blob_fields() -> None:
    beacon = find("blobs/extended_beacon_v6.blob")
    assert beacon is not None
    # Blank optional fields are left out; options go after the rest.
    assert compose_args(beacon, {"repeat_interval_ms": "9000"}) == "9000"
    assert (
        compose_args(beacon, {"repeat_interval_ms": "9000", "mpi_interval_ms": "2000"})
        == "9000;mpi_interval_ms=2000"
    )
    assert (
        compose_args(beacon, {"repeat_interval_ms": "9000", "history_count": "5"})
        == "9000;5"
    )
    i2c = find("blobs/recover_i2c_v1.blob")
    assert i2c is not None
    bus, mode = i2c.fields
    assert b.blob_field_picklist(bus) == ["1", "2", "3", "4"]
    assert b.blob_field_picklist(mode) == [
        "INFO_ONLY",
        "ENSURE_RECOVERED",
        "FORCE_RECOVER",
        "FORCE_BUS_CLEAR",
    ]
    assert b.blob_field_hint(bus).startswith("unsigned integer, 1 to 4 · 1=stack")
    assert b.blob_field_picklist(beacon.fields[0]) is None
    assert find("blobs/nope.blob") is None
    assert b.arg_default("exec_blob_from_fs", 1) == "0"


def test_parse_for_editing() -> None:
    assert b.parse("CTS1+hello_world()!") == ("hello_world", [])
    assert b.parse(" CTS1+eps_set_channel_enabled(mpi_5v,1) ") == (
        "eps_set_channel_enabled",
        ["mpi_5v", "1"],
    )
    assert b.parse("CTS1+adcs_set_run_mode(1,2)") == ("adcs_set_run_mode", ["1,2"])
    assert b.parse("CTS1+set_system_time()") == ("set_system_time", [""])
    assert b.parse("SSO+ping_ax100()") is None
    assert b.parse("CTS1+nope()") is None
    beacon = find("blobs/extended_beacon_v6.blob")
    assert beacon is not None
    for args in ("9000", "9000;5", "9000;mpi_interval_ms=2000"):
        assert compose_args(beacon, parse_args(beacon, args)) == args


def test_build_row_edits_keep_other_fields() -> None:
    row = plan_ops.FIELD_DEFAULTS | {
        "id": 7,
        "mode": "Interval",
        "tsexec_start": "2026-12-16 10:00:00",
        "tsexec_end": "2026-12-16 10:05:00",
        "interval": "30 sec",
        "repeat": "",
        "random": "",
    }
    built = b.build_row(
        "hello_world",
        [],
        tsexec_start="2026-12-16 10:00:00",
        resp_fname="",
        notes="",
        aos=None,
        los=None,
        base=row,
    )
    assert built["id"] == 7
    assert built["interval"] == "30 sec"
    assert built["telecommand"] == "CTS1+hello_world()"
    # A problem in a field the builder doesn't set is the sheet's to show.
    b.build_row(
        "hello_world",
        [],
        tsexec_start="2026-12-16 10:00:00",
        resp_fname="",
        notes="",
        aos=None,
        los=None,
        base=row | {"interval": "soon"},
    )
