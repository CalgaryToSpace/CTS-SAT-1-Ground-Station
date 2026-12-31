import math
import re
import subprocess
from pathlib import Path

import pytest
from cts1_mo_tools.cts1_spreadsheet_to_agenda import FIRST_TCMD
from cts1_mo_tools.cts1_validate_agenda import validate_agenda, validate_telecommand
from cts1_mo_tools.telecommand_spec import (
    CONFIG_DEFAULTS,
    CONFIG_STR_VARS,
    FIRMWARE_TAG,
    TELECOMMANDS,
)

FIRMWARE_REPO = Path(__file__).parents[4] / "CTS-SAT-1-OBC-Firmware"
TABLE_PATH = "firmware/Core/Src/telecommands/telecommand_definitions.c"
CONFIG_PATH = "firmware/Core/Src/config/configuration.c"


def _firmware_git(*args: str) -> str:
    try:
        return subprocess.run(  # noqa: S603
            ["git", "-C", FIRMWARE_REPO, *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"no firmware checkout with tag {FIRMWARE_TAG}")


def test_config_defaults_match_firmware() -> None:
    """Every config variable, and the value its definition starts it at."""
    table = _firmware_git("show", f"{FIRMWARE_TAG}:{CONFIG_PATH}")
    names = re.findall(r'\.variable_name = "(\w+)"', table)
    source = _firmware_git(
        "grep", "-hE", r"^(uint32_t|char) .+ = .+;", FIRMWARE_TAG, "--", "firmware/Core"
    )
    ints = re.findall(r"^uint32_t (\w+) = ([\d *]+);", source, re.MULTILINE)
    strs = re.findall(r'^char (\w+)\[\w+\] = "(.*)";', source, re.MULTILINE)
    # Some are products, e.g. 15 * 60.
    values = {n: math.prod(map(int, v.split("*"))) for n, v in ints} | dict(strs)
    assert {n: values[n] for n in names} == CONFIG_DEFAULTS
    assert {n for n in names if isinstance(values[n], str)} == set(CONFIG_STR_VARS)


def test_spec_matches_firmware_table() -> None:
    """Every telecommand's name, arg count and readiness, as the flight
    firmware's table has them."""
    table = _firmware_git("show", f"{FIRMWARE_TAG}:{TABLE_PATH}")
    entries = re.findall(
        r'\.tcmd_name = "(\w+)",.*?\.number_of_args = (\d+),'
        r".*?\.readiness_level = TCMD_READINESS_LEVEL_(?:FOR_)?(\w+)",
        table,
        re.DOTALL,
    )
    assert len(entries) == len(TELECOMMANDS)
    for name, n_args, readiness in entries:
        spec = TELECOMMANDS[name]
        assert (len(spec.args), spec.readiness.name) == (int(n_args), readiness)


def errors(line: str) -> list[str]:
    return [i.message for i in validate_telecommand(line) if i.severity == "error"]


@pytest.mark.parametrize(
    "line",
    [
        FIRST_TCMD,
        "CTS1+hello_world()@tssent=1765000000000@tsexec=1765000001000!",
        "CTS1+eps_set_channel_enabled(MPI_5V,1)@tssent=1!",
        "CTS1+adcs_set_wheel_speed(-100,0,32767)!",
        "CTS1+adcs_set_magnetorquer_output(-0.5,0,1.25)!",
        "CTS1+fs_write_file_hex(a.bin,0,DE AD_BE EF)!",
        "CTS1+bulkup64(SGVsbG8=)!",
        "CTS1+config_set_str_var(CONFIG_str_demo_var_1, hi there )!",
        "CTS1+exec_blob_from_fs(blobs/extended_beacon_v6.blob,0,3000;10)!",
        "CTS1+exec_blob_from_fs(blobs/extended_beacon_v7.blob,0,9000;5;mpi_history_count=20)!",
        "CTS1+exec_blob_from_fs(blobs/get_stored_beacons_v1.blob,0,ALL;max_count=5)!",
        "CTS1+exec_blob_from_fs(blobs/gnss_bestxyzb_ring_v2.blob,0,1;2;stop|FAKE)!",
        "CTS1+exec_blob_from_fs(blobs/adcs_tweak_config_v1.blob,0,25;203;112;64;16;int;23)!",
        "CTS1+comms_set_rf_switch_control_mode(adcs_flipped)!",
        "SSO+sync_sat_time_to_ground()!",
    ],
)
def test_valid(line: str) -> None:
    assert errors(line) == []


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("hello_world()!", "must start with 'CTS1+'"),
        ("CTS1+hello_world()", "has no '!'"),
        ("CTS1+hello_world()!!", "more than one '!'"),
        ("CTS1+Hello_world()!", "did you mean 'hello_world'"),
        ("CTS1+hello_world(1)!", "takes 0 args, got 1"),
        ("CTS1+set_system_time( 5)!", "isn't a valid unsigned integer"),
        ("CTS1+adcs_set_run_mode(4)!", "must be 0 to 3"),
        ("CTS1+adcs_set_wheel_speed(1,2,3.5)!", "isn't a valid integer"),
        ("CTS1+adcs_set_magnetorquer_output(1e3,0,0)!", "decimal number"),
        ("CTS1+eps_set_channel_enabled(mpi5v,1)!", "did you mean 'mpi_5v'"),
        ("CTS1+bulkup16(DEADBEE)!", "isn't hex bytes"),
        ("CTS1+bulkup64(SGV)!", "isn't base64"),
        ("CTS1+adcs_erase_sd_file_by_checksum(07)!", "exactly 2 bytes"),
        (
            "CTS1+config_set_int_var(COMMS_beacon_interval,5)!",
            "COMMS_beacon_interval_ms",
        ),
        (
            "CTS1+config_set_str_var(CONFIG_str_demo_var_1," + "x" * 25 + ")!",
            "at most 24",
        ),
        ("CTS1+stm32_internal_flash_page_erase(1,250,10)!", "runs past bank 1"),
        ("CTS1+hello_world()@tsexc=5!", "did you mean @tsexec="),
        ("CTS1+hello_world()@tssent=0!", "@tssent=0"),
        ("CTS1+hello_world()@resp_fname=a b!", "@resp_fname"),
        ("CTS1+hello_world()@sha256=" + "0" * 64 + "!", "@sha256 doesn't match"),
        ("CTS1+fs_delete_file(default_tcmd_agenda.txt)!", "never uplink"),
        ("CTS1+echo_back_args(" + "x" * 200 + ")!", "uplink limit"),
        ("CTS1+exec_blob_from_fs(blobs/recover_i2c_v1.blob,0,5;INFO_ONLY)!", "1..4"),
        ("CTS1+exec_blob_from_fs(blobs/copy_file_v1.blob,0,a;b;0)!", "takes 4 args"),
        (
            "CTS1+exec_blob_from_fs(blobs/extended_beacon_v6.blob,0,9000;mpi_history_count=20)!",
            "has no 'mpi_history_count' option",
        ),
        ("CTS1+exec_blob_from_fs(blobs/x.blob,00,1)!", "no spaces around"),
        ("SSO+ping()!", "SSO+ lines are"),
    ],
)
def test_invalid(line: str, why: str) -> None:
    assert any(why in e for e in errors(line)), errors(line)


def test_warnings() -> None:
    def warnings(line: str) -> list[str]:
        return [
            i.message for i in validate_telecommand(line) if i.severity == "warning"
        ]

    assert warnings("CTS1+fs_format_storage()!") == [
        "readiness level is RECOVERY_OR_EXPERT"
    ]
    assert (
        "raised to 2500"
        in warnings("CTS1+exec_blob_from_fs(blobs/extended_beacon_v6.blob,0,1000)!")[0]
    )
    assert "is ignored" in warnings("CTS1+hello_world()@tssent=5#x!")[0]


def test_agenda() -> None:
    agenda = f"""# A comment
{FIRST_TCMD}
CTS1+hello_world()@tssent=10@tsexec=20!  # copies are fine
CTS1+hello_world()@tssent=10@tsexec=20!
CTS1+reboot()@tssent=10!
CTS1+hello_world()!
CTS1+hello_world()@tssent=30@tsexec=20!
"""
    found = [(n, i.severity, i.message) for n, i in validate_agenda(agenda, now_ms=15)]
    assert found == [
        (5, "error", "@tssent=10 is also line 3's, so it's skipped"),
        (6, "warning", "no @tssent: rejected when TCMD_require_unique_tssent=1"),
        (7, "warning", "@tsexec is before @tssent: runs on arrival"),
    ]
    assert validate_agenda("CTS1+hello_world()@tssent=1@tsexec=2!", now_ms=3)[0][
        1
    ].message == ("@tsexec is in the past: runs on arrival")


def test_agenda_too_big() -> None:
    agenda = "".join(
        f"CTS1+hello_world()@tssent={n}@tsexec={n}!\n" for n in range(1, 752)
    )
    assert [(n, i.severity) for n, i in validate_agenda(agenda)] == [
        (0, "error"),
        (0, "warning"),
    ]
