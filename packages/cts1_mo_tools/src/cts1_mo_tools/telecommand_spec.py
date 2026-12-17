"""What the satellite's flight firmware accepts as a telecommand: every
telecommand's name, readiness level, and the type and practical limits of
each of its arguments.

Source: CTS-SAT-1-OBC-Firmware, tag `FIRMWARE_TAG` (the firmware flying). The
names, argument counts and readiness levels are its
`TCMD_telecommand_definitions[]` table; each argument's type is the
`TCMD_extract_*_arg` helper its `TCMDEXEC_*` function parses it with (as in
simple_sat_ops' `tcmd_spec.c`); and its limits are the checks that function
(or the driver it hands the value to) makes -- including a narrowing cast,
which would silently change an out-of-range value. Argument descriptions are
the firmware's own `- Arg N:` docs. `test_telecommand_spec` checks the table
against a firmware checkout, when there's one beside this repo.

When the flight firmware changes, update `FIRMWARE_TAG` and re-check each
changed `TCMDEXEC_*` function by hand.
"""

# The table of telecommands reads better with long lines and one-letter Arg
# constructors (U = unsigned integer, ...).
# ruff: noqa: E501, E743, N802

from __future__ import annotations

__all__ = [
    "ARGS_MAX_LEN",
    "CONFIG_INT_VARS",
    "CONFIG_STR_VARS",
    "FIRMWARE_TAG",
    "LFS_MAX_PATH_LEN",
    "TELECOMMANDS",
    "Arg",
    "Issue",
    "Kind",
    "Readiness",
    "Telecommand",
]

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

FIRMWARE_TAG: Final = "sat-1-rc3"

# Firmware constants (telecommand_types.h, littlefs_constants.h, ...).
ARGS_MAX_LEN: Final = 240 - 1  # TCMD_ARGS_STR_NO_PARENS_SIZE, less the NUL.
LFS_MAX_PATH_LEN: Final = 200 - 1  # LFS_MAX_PATH_LENGTH, less the NUL.
_CONFIG_NAME_MAX_LEN: Final = 200 - 1  # CONFIG_MAX_VARIABLE_NAME_LENGTH.
_RESPONSE_BUF_LEN: Final = 2048  # TCMD_MAX_RESPONSE_BUFFER_LENGTH.
_FLASH_CHIPS: Final = 8  # FLASH_NUMBER_OF_FLASH_DEVICES
_FLASH_PAGE_BYTES: Final = 2048  # FLASH_CHIP_PAGE_SIZE_BYTES
_FLASH_PAGES: Final = 134217728 // _FLASH_PAGE_BYTES  # FLASH_CHIP_SIZE_BYTES / page
_LOG_SINKS: Final = (1 << 4) - 1  # LOG_SINK_ALL: a bitmask of sinks.
_LOG_SYSTEMS: Final = (1 << 15) - 1  # LOG_SYSTEM_ALL: a bitmask of subsystems.
_LOG_SEVERITIES: Final = (1 << 5) - 1  # Every LOG_SEVERITY_* bit.

U8: Final = 0xFF
U16: Final = 0xFFFF
U32: Final = 0xFFFF_FFFF
U64_DIGITS: Final = 19  # TCMD_ascii_to_uint64's limit.


class Readiness(IntEnum):
    """`TCMD_readiness_level_enum_t`."""

    OPERATION = 0
    RECOVERY_OR_EXPERT = 10
    FLIGHT_TESTING = 20
    GROUND_USAGE_ONLY = 30
    HIGH_RISK_AND_UNSAFE = 40


OP = Readiness.OPERATION
EXPERT = Readiness.RECOVERY_OR_EXPERT
TESTING = Readiness.FLIGHT_TESTING
GROUND = Readiness.GROUND_USAGE_ONLY
UNSAFE = Readiness.HIGH_RISK_AND_UNSAFE


class Kind(StrEnum):
    """How the firmware parses an argument (`telecommand_args_helpers.c`)."""

    UINT = "unsigned integer"  # TCMD_extract_uint64_arg: 1-19 digits.
    INT = "integer"  # TCMD_extract_int64_arg: optional "-", then digits.
    DOUBLE = "decimal number"  # TCMD_extract_double_arg: no exponent, no "+".
    STR = "string"  # TCMD_extract_string_arg: trimmed of spaces/tabs.
    HEX = "hex bytes"  # TCMD_extract_hex_array_arg.
    BASE64 = "base64"  # TCMD_extract_base64_array_arg.


@dataclass(frozen=True)
class Issue:
    """A problem with a telecommand. An error means the satellite would reject
    it (or do something else than meant); a warning, that it's risky."""

    severity: Literal["error", "warning"]
    message: str

    @classmethod
    def error(cls, message: str) -> Issue:
        return cls("error", message)

    @classmethod
    def warning(cls, message: str) -> Issue:
        return cls("warning", message)


@dataclass(frozen=True, kw_only=True)
class Arg:
    """One argument, and what the firmware does with it."""

    doc: str
    kind: Kind
    min: float | None = None
    """For UINT/INT/DOUBLE, the smallest value; for HEX, the fewest bytes."""
    max: float | None = None
    choices: tuple[str, ...] = ()
    """For STR, the allowed values (case-insensitive, as `strcasecmp`)."""
    max_len: int | None = None
    """STR: most characters, after trimming (the buffer, less its NUL).
    HEX/BASE64: most bytes."""
    exact_len: int | None = None
    """HEX: exactly this many bytes."""
    whole: bool = False
    """Read from the whole argument string (atoi/strcasecmp/as-is), not by
    an extract helper: not trimmed, and an UINT is read by `atoi`."""


@dataclass(frozen=True)
class Telecommand:
    name: str
    readiness: Readiness
    args: tuple[Arg, ...] = ()
    check: Callable[[list[str]], list[Issue]] | None = field(
        default=None, compare=False
    )
    """Rules across arguments: the problems with these (already
    individually valid) argument values."""


def U(doc: str, lo: float | None = None, hi: float | None = None, **kw: object) -> Arg:
    return Arg(doc=doc, kind=Kind.UINT, min=lo, max=hi, **kw)  # pyright: ignore[reportArgumentType]


def I(doc: str, lo: float | None = None, hi: float | None = None) -> Arg:
    return Arg(doc=doc, kind=Kind.INT, min=lo, max=hi)


def D(doc: str, lo: float | None = None, hi: float | None = None) -> Arg:
    return Arg(doc=doc, kind=Kind.DOUBLE, min=lo, max=hi)


def S(
    doc: str,
    max_len: int | None = None,
    choices: tuple[str, ...] = (),
    *,
    whole: bool = False,
) -> Arg:
    return Arg(doc=doc, kind=Kind.STR, max_len=max_len, choices=choices, whole=whole)


def H(doc: str, max_len: int | None = None, exact_len: int | None = None) -> Arg:
    return Arg(doc=doc, kind=Kind.HEX, max_len=max_len, exact_len=exact_len)


def B(doc: str, max_len: int | None = None) -> Arg:
    return Arg(doc=doc, kind=Kind.BASE64, max_len=max_len)


def BOOL(doc: str) -> Arg:
    return U(doc, 0, 1)


def PATH(doc: str) -> Arg:
    """A LittleFS path, into a LFS_MAX_PATH_LENGTH buffer."""
    return S(doc, LFS_MAX_PATH_LEN)


# ---------------------------------------------------------------------------
# Value sets the firmware matches strings against.
# ---------------------------------------------------------------------------

# EPS_channel_from_str (eps_channel_control.c).
EPS_CHANNELS: Final = (
    *(str(n) for n in range(17)),
    "vbatt_stack",
    "stack_vbatt",
    "stack_5v",
    "5v_stack",
    "stack_3v3",
    "3v3_stack",
    "camera",
    "uhf_antenna_deploy",
    "antenna_deploy",
    "antenna",
    "ants",
    "gnss",
    "5v_mpi",
    "mpi_5v",
    "12v_mpi",
    "mpi_12v",
    "boom",
)
# COMMS_rf_switch_control_mode_enum_from_string (rf_antenna_switch.c).
RF_SWITCH_MODES: Final = (
    "TOGGLE_BEFORE_EVERY_BEACON",
    "before_every_beacon",
    "before_beacon",
    "TOGGLE_BEFORE_BEACON",
    "TOGGLE",
    "0",
    "DEFAULT",
    "FORCE_ANT1",
    "FORCE_ANT_1",
    "ANT1",
    "ANT_1",
    "ANTENNA_1",
    "ANTENNA1",
    "1",
    "FORCE_ANT2",
    "FORCE_ANT_2",
    "ANT2",
    "ANT_2",
    "ANTENNA_2",
    "ANTENNA2",
    "2",
    "USE_ADCS_NORMAL",
    "USE_ADCS",
    "ADCS",
    "ADCS_NORMAL",
    "USE_ADCS_FLIPPED",
    "USE_ADCS_FLIP",
    "ADCS_FLIPPED",
    "ADCS_FLIP",
)
# UART_get_port_handle_by_name, as each telecommand's docs list it.
UART_TX_PORTS: Final = ("MPI", "GNSS", "CAMERA", "EPS")
UART_BAUD_PORTS: Final = (*UART_TX_PORTS, "AX100", "DEBUG")
ANTENNA_MCUS: Final = ("A", "B")
CAMERA_BAUD_RATES: Final = (
    1200,
    2400,
    9600,
    19200,
    38400,
    57600,
    115200,
    230400,
    460800,
    921600,
)
CAMERA_LIGHTING: Final = ("d", "m", "n", "s")

# configuration.c: CONFIG_int_config_variables[] (uint32 values) and
# CONFIG_str_config_variables[] (-> the longest value, its buffer less NUL).
# The firmware matches names case-insensitively.
CONFIG_INT_VARS: Final = (
    "CONFIG_int_demo_var_1",
    "CONFIG_EPS_enable_uart_debug_print",
    "TASK_heartbeat_period_ms",
    "EPS_monitor_interval_ms",
    "EPS_monitor_safety_adcs_interval_ms",
    "EPS_time_sync_period_sec",
    "EPS_max_time_deviation_for_sync_ms",
    "STM32_system_reset_interval_sec",
    "STM32_system_reset_no_uplink_interval_sec",
    "LOG_file_flush_interval_sec",
    "LOG_file_rotation_interval_sec",
    "COMMS_beacon_interval_ms",
    "LOG_timestamp_prefix_format",
    "TCMD_enqueue_from_agenda_file_interval_ms",
    "TCMD_enqueue_grace_period_ms",
    "AX100_enable_downlink_uart_logs",
    "AX100_enable_downlink_inhibited_uart_logs",
    "TCMD_handle_umbilical_tcmds_interval_ms",
    "TCMD_handle_ax100_tcmds_interval_ms",
    "TCMD_require_valid_sha256",
    "TCMD_require_unique_tssent",
    "TCMD_max_consecutive_burst_execution_size",
    "COMMS_bulk_downlink_delay_per_packet_ms",
    "COMMS_uptime_to_start_ant_deployment_sec",
    "COMMS_max_duration_without_uplink_before_setting_default_rf_switch_mode_sec",
    "MPI_max_temperature_shutoff_celcius",
    "MPI_max_recording_duration_sec",
    "GNSS_write_cmd_mode_data_to_firehose_file",
)
CONFIG_STR_VARS: Final = {
    "CONFIG_str_demo_var_1": 24,
    "CONFIG_str_demo_var_2": 49,
    "COMMS_beacon_friendly_message_str": 41,  # COMMS_BEACON_FRIENDLY_MESSAGE_SIZE (42)
    "TCMD_active_agenda_filename": LFS_MAX_PATH_LEN,
}


def _lookup(names: tuple[str, ...] | dict[str, int], name: str) -> str | None:
    """`name` as `names` spells it, matched case-insensitively."""
    return next((n for n in names if n.lower() == name.strip().lower()), None)


def _check_config_int(args: list[str]) -> list[Issue]:
    if _lookup(CONFIG_INT_VARS, args[0]) is None:
        hint = (
            " (that's a string variable)" if _lookup(CONFIG_STR_VARS, args[0]) else ""
        )
        return [
            Issue.error(f"unknown integer config variable {args[0].strip()!r}{hint}")
        ]
    return []


def _check_config_str(args: list[str]) -> list[Issue]:
    name = _lookup(CONFIG_STR_VARS, args[0])
    if name is None:
        hint = (
            " (that's an integer variable)" if _lookup(CONFIG_INT_VARS, args[0]) else ""
        )
        return [
            Issue.error(f"unknown string config variable {args[0].strip()!r}{hint}")
        ]
    value = args[1].strip()
    if len(value) > CONFIG_STR_VARS[name]:
        return [
            Issue.error(
                f"{name} holds at most {CONFIG_STR_VARS[name]} chars, got {len(value)}"
            )
        ]
    if name == "TCMD_active_agenda_filename":
        return [
            Issue.warning(
                "the satellite runs this file's telecommands at every boot: a bad one can boot-loop it"
            )
        ]
    return []


def _check_config_get(
    names: tuple[str, ...] | dict[str, int], kind: str
) -> Callable[[list[str]], list[Issue]]:
    def check(args: list[str]) -> list[Issue]:
        # Looked up as-is (not trimmed): the whole argument string.
        if _lookup(names, args[0]) is None or args[0] != args[0].strip():
            return [Issue.error(f"unknown {kind} config variable {args[0]!r}")]
        return []

    return check


def _check_heatshrink(args: list[str]) -> list[Issue]:
    if int(args[3]) >= int(args[2]):
        return [Issue.error("lookahead_sz2 must be less than window_sz2")]
    return []


def _check_page_erase(args: list[str]) -> list[Issue]:
    bank, start, count = (int(a) for a in args)
    first, last = (0, 255) if bank == 1 else (256, 511)
    if not first <= start <= last:
        return [
            Issue.error(
                f"bank {bank}'s pages are {first}-{last}, got start page {start}"
            )
        ]
    if start + count - 1 > last:
        return [
            Issue.error(
                f"erasing {count} pages from {start} runs past bank {bank}'s last page {last}"
            )
        ]
    return []


def _check_agenda_delete_by_name(args: list[str]) -> list[Issue]:
    if args[0].lower() not in {n.lower() for n in TELECOMMANDS}:
        return [Issue.error(f"{args[0]!r} isn't a telecommand name")]
    return []


def _check_transceiver_mode(args: list[str]) -> list[Issue]:
    if args[0].upper() not in ("MISO", "MOSI", "DUPLEX"):
        return [
            Issue.warning(
                f"{args[0]!r} isn't MISO, MOSI or DUPLEX, so it disables the transceiver"
            )
        ]
    return []


def _check_bulk_downlink(args: list[str]) -> list[Issue]:
    issues = [
        Issue.warning(
            "this telecommand has a known bug; prefer exec_blob_from_fs with bulk_downlink_start_v3"
        )
    ]
    if not 0 < int(args[2]) <= 1_000_000:  # noqa: PLR2004 -- the firmware's cap.
        issues.append(Issue.warning(f"max bytes {args[2]} means 1000000 (1 MB)"))
    return issues


def _check_blob(args: list[str]) -> list[Issue]:
    # The firmware finds the blob's arguments at `len(path) + 3` chars in, so
    # the path can't be padded and the load location must be one digit.
    if args[0] != args[0].strip() or len(args[1]) != 1:
        return [
            Issue.error(
                "no spaces around the blob path or location, so the blob gets the right arguments"
            )
        ]
    from cts1_mo_tools import blob_spec  # noqa: PLC0415 -- it imports this module.

    return blob_spec.check_blob_args(args[0], args[2])


_FILE_OFFSET = "Start offset (bytes). Nominally, pick 0."
_ANT_MCU = 'Which antenna deployment MCU (and I2C bus): "A" or "B"'
_CHIP = "Chip Number (CS number) as uint"
_PAGE = "Page number as uint"
_ADCS_CRC16 = 'The CRC16 checksum of the file as two hex bytes in order (e.g. "07 ff" becomes 0x07ff)'

_t = Telecommand
_TABLE: Final[tuple[Telecommand, ...]] = (
    _t("hello_world", OP),
    _t("obc_firmware_version", OP),
    _t("core_system_stats", OP),
    _t("get_all_system_thermal_info", OP),
    _t("get_system_time", OP),
    _t(
        "set_system_time_approx", OP, (U("Unix epoch time in milliseconds (uint64_t)"),)
    ),
    _t("set_system_time", OP, (U("Unix epoch time in milliseconds (uint64_t)"),)),
    _t(
        "correct_system_time",
        OP,
        (
            Arg(
                doc="Correction time in milliseconds (int64_t). Positive = forward, negative = backward.",
                kind=Kind.INT,
                whole=True,
            ),
        ),
    ),
    _t("set_eps_time_based_on_obc_time", OP),
    _t("set_obc_time_based_on_eps_time", OP),
    _t("set_obc_time_based_on_gnss_time", OP),
    _t("set_obc_time_based_on_gnss_pps", OP),
    _t("available_telecommands", OP),
    _t("reboot", OP),
    _t(
        "exec_blob_from_fs",
        EXPERT,
        (
            PATH("File name of the blob"),
            U(
                "Where to load blob (0=malloc, 1=mpi_buffer_one, 2=mpi_buffer_two)",
                0,
                2,
            ),
            S("Argument to pass to the blob function (e.g., another filename)"),
        ),
        _check_blob,
    ),
    _t("scan_i2c_bus", OP, (U("I2C bus to scan (1-4)", 1, 4, whole=True),)),
    _t("scan_i2c_bus_verbose", OP, (U("I2C bus to scan (1-4)", 1, 4, whole=True),)),
    _t("system_self_check_failures_as_json", OP),
    _t("system_self_check_as_json", OP),
    _t("obc_get_rbf_state", OP),
    _t(
        "uart_send_hex",
        OP,
        (
            S(
                "UART port name to send data to: MPI, GNSS, CAMERA, EPS (case insensitive)",
                9,
                UART_TX_PORTS,
            ),
            H("Data to be sent (bytes specified as hex)"),
        ),
    ),
    _t(
        "uart_send_str",
        OP,
        (
            S(
                "UART port name to send data to: MPI, GNSS, CAMERA, EPS (case insensitive)",
                9,
                UART_TX_PORTS,
            ),
            S("Data to be sent (bytes specified as a string)"),
        ),
    ),
    _t(
        "uart_send_hex_get_response_hex",
        OP,
        (
            S(
                "UART port name to send data to: MPI, GNSS, CAMERA, EPS (case insensitive)",
                9,
                UART_TX_PORTS,
            ),
            H("Data to be sent (bytes specified as hex)"),
        ),
    ),
    _t("uart_get_last_rx_times_json", OP),
    _t("uart_get_errors_json", OP),
    _t(
        "uart_set_baud_rate",
        OP,
        (
            S(
                "UART port name: MPI, GNSS, CAMERA, EPS, AX100, DEBUG (case insensitive)",
                9,
                UART_BAUD_PORTS,
            ),
            U(
                "Baud rate to set the STM32 UART peripheral to (in bits per second)",
                1,
                921600,
            ),
        ),
    ),
    _t("echo_back_args", OP, (S("The string to echo back.", whole=True),)),
    _t(
        "echo_back_uint32_args",
        OP,
        (
            U("The first integer to echo back.", 0, U32),
            U("The second integer to echo back.", 0, U32),
            U("The third integer to echo back.", 0, U32),
        ),
    ),
    _t("run_all_unit_tests", OP),
    _t(
        "demo_blocking_delay",
        TESTING,
        (U("delay_ms - milliseconds to delay for", 0, 300_000),),
    ),
    _t(
        "demo_os_delay",
        TESTING,
        (U("delay_ms - milliseconds to delay for", 0, 300_000),),
    ),
    _t(
        "config_set_int_var",
        OP,
        (
            S("variable name", _CONFIG_NAME_MAX_LEN),
            U("new value", 0, U32),
        ),
        _check_config_int,
    ),
    _t(
        "config_set_str_var",
        OP,
        (
            S("variable name", _CONFIG_NAME_MAX_LEN),
            S("new value", _CONFIG_NAME_MAX_LEN),
        ),
        _check_config_str,
    ),
    _t(
        "config_get_int_var_json",
        OP,
        (S("variable name", whole=True),),
        _check_config_get(CONFIG_INT_VARS, "integer"),
    ),
    _t(
        "config_get_str_var_json",
        OP,
        (S("variable name", whole=True),),
        _check_config_get(CONFIG_STR_VARS, "string"),
    ),
    _t("config_get_all_vars_jsonl", OP),
    _t("config_get_all_int_vars_json", OP),
    _t("flash_activate_each_cs", TESTING),
    _t("flash_each_is_reachable", OP),
    _t(
        "flash_read_hex",
        OP,
        (
            U(_CHIP, 0, _FLASH_CHIPS - 1),
            U(_PAGE, 0, _FLASH_PAGES - 1),
            U("Number of bytes to read as uint", 1, _FLASH_PAGE_BYTES),
        ),
    ),
    _t(
        "flash_write_hex",
        TESTING,
        (
            U(_CHIP, 0, _FLASH_CHIPS - 1),
            U(_PAGE, 0, _FLASH_PAGES - 1),
            H("Hex string of bytes to write", _FLASH_PAGE_BYTES),
        ),
    ),
    _t(
        "flash_erase",
        TESTING,
        (U(_CHIP, 0, _FLASH_CHIPS - 1), U(_PAGE, 0, _FLASH_PAGES - 1)),
    ),
    _t(
        "flash_benchmark_erase_write_read",
        TESTING,
        (
            U(_CHIP, 0, _FLASH_CHIPS - 1),
            U("Test Data Address as uint"),
            U("Test Data Length as uint"),
        ),
    ),
    _t("flash_reset", TESTING, (U(_CHIP, 0, _FLASH_CHIPS - 1),)),
    _t("flash_read_status_register", OP, (U(_CHIP, 0, _FLASH_CHIPS - 1),)),
    _t("flash_force_corrupt_filesystem", UNSAFE, (U(_CHIP, 0, _FLASH_CHIPS - 1),)),
    _t("fs_format_storage", EXPERT),
    _t("fs_mount", OP),
    _t("fs_unmount", OP),
    _t(
        "fs_list_directory",
        OP,
        (
            PATH("Root Directory path as string"),
            U("(Offset) Number of entries to skip at the beginning", 0, U16),
            U("(Count) Number entries to display", 0, U16),
        ),
    ),
    _t(
        "fs_list_directory_json",
        OP,
        (
            PATH("Root Directory path as string"),
            U("(Offset) Number of entries to skip at the beginning", 0, U16),
            U("(Count) Number entries to display", 0, U16),
        ),
    ),
    _t(
        "fs_make_directory",
        OP,
        (PATH('Directory Name as string (e.g., "/dir1", "/dir1/subdir1")'),),
    ),
    _t(
        "fs_write_file_str",
        OP,
        (PATH("File path as string"), S("String to write to file", 511)),
    ),
    _t(
        "fs_write_file_hex",
        OP,
        (
            PATH("File path as string"),
            U("Offset within the file to start writing", 0, U32),
            H('Hex string to write to file (e.g., "DEADBEEF" or "DE AD BE EF")'),
        ),
    ),
    _t("fs_delete_file", OP, (PATH("File name to be deleted"),)),
    _t("fs_delete_dir", OP, (PATH("Directory name to be deleted"),)),
    # 0 is rejected, despite the firmware docs' "0 to read max".
    _t(
        "fs_read_file_hex",
        OP,
        (
            PATH("File path as string"),
            U(_FILE_OFFSET, 0, U32),
            U("Length to read (bytes)", 1, _RESPONSE_BUF_LEN // 2 - 1),
        ),
    ),
    _t(
        "fs_read_text_file",
        OP,
        (
            PATH("File path as string"),
            U(_FILE_OFFSET, 0, U32),
            U("Length to read (bytes)", 1, _RESPONSE_BUF_LEN - 1),
        ),
    ),
    _t(
        "fs_read_file_sha256_hash_json",
        OP,
        (
            PATH("File path as string"),
            U(_FILE_OFFSET, 0, U32),
            U("Length to read (bytes). 0 to read to the end.", 0, U32),
        ),
    ),
    _t(
        "fs_demo_write_then_read",
        TESTING,
        (S("File path as string", LFS_MAX_PATH_LEN, whole=True),),
    ),
    _t(
        "fs_demo_write_random_data",
        TESTING,
        (
            PATH("File path as string"),
            U("File size in bytes (approx., best-effort)", 0, 0x7FFF_FFFE),
            U(
                "Amount of randomness - 0 = none, 1 = highly predictable, 255 = very random",
                0,
                U8,
            ),
        ),
    ),
    _t(
        "fs_benchmark_write_read",
        TESTING,
        (U("Write chunk size (bytes)"), U("Write chunk count")),
    ),
    _t("fs_get_filesystem_stats_json", OP),
    _t(
        "fs_compress_file_with_heatshrink",
        OP,
        (
            PATH("Input file path"),
            PATH('Output file path (e.g., suffix with ".hs")'),
            U("window_sz2 (min 4, recommended 8, max 15)", 4, 15),
            U("lookahead_sz2 (min 3, recommended 4, less than window_sz2)", 3, 14),
        ),
        _check_heatshrink,
    ),
    _t(
        "fs_count_str_occurrences",
        OP,
        (PATH("File path as string (haystack)"), S("Needle string to search for", 255)),
    ),
    _t(
        "fs_find_nth_str_occurrence",
        OP,
        (
            PATH("File path as string (haystack)"),
            S("Needle string to search for", 255),
            U("N (1-based)", 1, U32),
        ),
    ),
    _t(
        "fs_count_hex_occurrences",
        OP,
        (
            PATH("File path as string (haystack)"),
            H('Hex string to search for (e.g. "DEADBEEF")'),
        ),
    ),
    _t(
        "fs_find_nth_hex_occurrence",
        OP,
        (
            PATH("File path as string (haystack)"),
            H("Hex string to search for"),
            U("N (1-based)", 1, U32),
        ),
    ),
    _t("adcs_ack", OP),
    _t(
        "adcs_set_wheel_speed",
        OP,
        tuple(I(f"wheel speed {a} value [rpm]", -32768, 32767) for a in "xyz"),
    ),
    _t("adcs_reset", OP),
    _t("adcs_identification", OP),
    _t("adcs_program_status", OP),
    _t("adcs_communication_status", OP),
    _t("adcs_deploy_magnetometer", OP, (U("timeout for deployment [seconds]", 0, U8),)),
    _t(
        "adcs_set_run_mode",
        OP,
        (U("run mode: off (0), enabled (1), triggered (2), or simulation (3)", 0, 3),),
    ),
    _t("adcs_clear_errors", OP),
    _t(
        "adcs_attitude_control_mode",
        OP,
        (
            U("Control mode to set (Table 77 in Firmware Manual)", 0, 15),
            U("Timeout to set control mode [seconds]", 0, U16),
        ),
    ),
    _t(
        "adcs_attitude_estimation_mode",
        OP,
        (U("Attitude estimation mode to set (Table 79 in Firmware Manual)", 0, 7),),
    ),
    _t("adcs_run_once", OP),
    _t(
        "adcs_set_magnetometer_mode",
        OP,
        (
            U(
                "magnetometer mode (0 = main/Signal MCU, 1 = redundant/Signal MCU, 2 = main/Motor MCU, 3 = none)",
                0,
                3,
            ),
        ),
    ),
    _t(
        "adcs_set_magnetorquer_output",
        OP,
        tuple(D(f"magnetorquer {a} duty cycle (double)") for a in "xyz"),
    ),
    _t("adcs_save_config", OP),
    _t("adcs_estimate_angular_rates", OP),
    _t("adcs_get_llh_position", OP),
    _t("adcs_get_power_control", OP),
    _t(
        "adcs_set_power_control",
        OP,
        tuple(
            U(f"{part} power control mode (0 = off, 1 = on, 2 = same)", 0, 2)
            for part in (
                "CubeControl signal",
                "CubeControl motor",
                "CubeSense 1",
                "CubeSense 2",
                "CubeStar",
                "CubeWheel 1",
                "CubeWheel 2",
                "CubeWheel 3",
                "Motor",
                "GPS",
            )
        ),
    ),
    _t(
        "adcs_enter_low_power_mode",
        OP,
        (U("Keep the attitude stable (1), or disable control entirely (0)", 0, 1),),
    ),
    _t("adcs_track_sun", OP),
    _t(
        "adcs_set_magnetometer_config",
        OP,
        (
            D("Mounting transform alpha angle [deg]"),
            D("Mounting transform beta angle [deg]"),
            D("Mounting transform gamma angle [deg]"),
            D("Channel 1 offset value"),
            D("Channel 2 offset value"),
            D("Channel 3 offset value"),
            *(
                D(f"Value ({ij}) of the magnetometer sensitivity matrix")
                for ij in (
                    "1, 1",
                    "2, 2",
                    "3, 3",
                    "1, 2",
                    "1, 3",
                    "2, 1",
                    "2, 3",
                    "3, 1",
                    "3, 2",
                )
            ),
        ),
    ),
    _t("adcs_bootloader_clear_errors", OP),
    _t(
        "adcs_set_unix_time_save_mode",
        OP,
        (
            BOOL("whether to save the current Unix time immediately (1/0)"),
            BOOL(
                "whether to save the current Unix time whenever a command updates it (1/0)"
            ),
            BOOL("whether to save the current Unix time periodically (1/0)"),
            U("the period of saving the current Unix time (in seconds)", 0, U8),
        ),
    ),
    _t("adcs_get_unix_time_save_mode", OP),
    _t(
        "adcs_set_sgp4_orbit_params",
        OP,
        (
            D("inclination (degrees)", 0, 180),
            D("eccentricity (dimensionless)", 0, 1),
            D("right ascension of the ascending node (degrees)", 0, 360),
            D("argument of perigee (degrees)", 0, 360),
            D("b-star drag term (dimensionless)"),
            D("mean motion (orbits per day)", 0),
            D("mean anomaly (degrees)", 0, 360),
            D("epoch (integer component is year, decimal component is day)"),
        ),
    ),
    _t("adcs_get_sgp4_orbit_params", OP),
    _t("adcs_save_orbit_params", OP),
    _t("adcs_rate_sensor_rates", OP),
    _t("adcs_get_wheel_speed", OP),
    _t("adcs_get_magnetorquer_command", OP),
    _t("adcs_get_raw_magnetometer_values", OP),
    _t("adcs_estimate_fine_angular_rates", OP),
    _t("adcs_get_magnetometer_config", OP),
    _t("adcs_get_commanded_attitude_angles", OP),
    _t(
        "adcs_set_commanded_attitude_angles",
        OP,
        tuple(D(f"{a} attitude angle (double)") for a in "xyz"),
    ),
    _t(
        "adcs_set_estimation_params",
        OP,
        (
            D("magnetometer_rate_filter_system_noise (float)"),
            D("extended_kalman_filter_system_noise (float)"),
            D("coarse_sun_sensor_measurement_noise (float)"),
            D("sun_sensor_measurement_noise (float)"),
            D("nadir_sensor_measurement_noise (float)"),
            D("magnetometer_measurement_noise (float)"),
            D("star_tracker_measurement_noise (float)"),
            BOOL("use_sun_sensor (bool)"),
            BOOL("use_nadir_sensor (bool)"),
            BOOL("use_css (bool)"),
            BOOL("use_star_tracker (bool)"),
            BOOL("nadir_sensor_terminator_test (bool)"),
            BOOL("automatic_magnetometer_recovery (bool)"),
            U("magnetometer_mode (enum 0-3)", 0, 3),
            U("magnetometer_selection_for_raw_magnetometer_telemetry (enum 0-3)", 0, 3),
            BOOL("automatic_estimation_transition_due_to_rate_sensor_errors (bool)"),
            U("error_counter_reset_period_min (uint8)", 0, U8),
        ),
    ),
    _t("adcs_get_estimation_params", OP),
    _t(
        "adcs_set_augmented_sgp4_params",
        OP,
        (
            D("incl_coefficient"),
            D("raan_coefficient"),
            D("ecc_coefficient"),
            D("aop_coefficient"),
            D("time_coefficient"),
            D("pos_coefficient"),
            D("maximum_position_error"),
            U("augmented_sgp4_filter (0 = lowpass, 1 = average)", 0, 1),
            D("xp_coefficient"),
            D("yp_coefficient"),
            U("gps_roll_over (GPS roll over number)", 0, U8),
            D("position_sd"),
            D("velocity_sd"),
            U("min_satellites", 0, U8),
            D("time_gain"),
            D("max_lag"),
            U("min_samples", 0, U16),
        ),
    ),
    _t("adcs_get_augmented_sgp4_params", OP),
    _t(
        "adcs_set_tracking_controller_target_reference",
        OP,
        (
            D("longitude (degrees)", -180, 360),
            D("latitude (degrees)", -90, 90),
            D("altitude"),
        ),
    ),
    _t("adcs_get_tracking_controller_target_reference", OP),
    _t(
        "adcs_set_rate_gyro_config",
        OP,
        (
            *(
                U(
                    f"gyro{n} axis (0-5 = +x,-x,+y,-y,+z,-z; 6 = not used; 7 = +xy 45 degrees)",
                    0,
                    7,
                )
                for n in (1, 2, 3)
            ),
            D("x_rate_offset (x-rate sensor offset)"),
            D("y_rate_offset (y-rate sensor offset)"),
            D("z_rate_offset (z-rate sensor offset)"),
            U("rate_sensor_mult (multiplier of rate sensor measurement)", 0, U8),
        ),
    ),
    _t("adcs_get_rate_gyro_config", OP),
    _t("adcs_estimated_attitude_angles", OP),
    _t("adcs_magnetic_field_vector", OP),
    _t("adcs_fine_sun_vector", OP),
    _t("adcs_nadir_vector", OP),
    _t("adcs_commanded_wheel_speed", OP),
    _t("adcs_igrf_magnetic_field_vector", OP),
    _t("adcs_quaternion_error_vector", OP),
    _t("adcs_estimated_gyro_bias", OP),
    _t("adcs_estimation_innovation_vector", OP),
    _t("adcs_raw_cam1_sensor", OP),
    _t("adcs_raw_cam2_sensor", OP),
    _t("adcs_raw_coarse_sun_sensor_1_to_6", OP),
    _t("adcs_raw_coarse_sun_sensor_7_to_10", OP),
    _t("adcs_cubecontrol_current", OP),
    _t("adcs_measurements", OP),
    _t(
        "adcs_download_sd_file_by_index",
        OP,
        (U("The index of the file to download", 0, U16),),
    ),
    _t("adcs_download_sd_file_by_checksum", OP, (H(_ADCS_CRC16, exact_len=2),)),
    _t(
        "adcs_generic_command",
        OP,
        (
            U(
                "ID of the telecommand to send (0-127; see Firmware Reference Manual)",
                0,
                127,
            ),
            H("hex array of data bytes", 504),
        ),
    ),
    _t(
        "adcs_generic_bootloader_command",
        OP,
        (
            U(
                "ID of the telecommand to send (0-127; see Firmware Reference Manual)",
                0,
                127,
            ),
            H("hex array of data bytes", 504),
        ),
    ),
    _t(
        "adcs_generic_telemetry_request",
        OP,
        (
            U(
                "ID of the telemetry request to send (128-255; see Firmware Reference Manual)",
                128,
                255,
            ),
            U("number of data bytes expected to receive from the ADCS", 0, 504),
        ),
    ),
    _t("adcs_acp_execution_state", OP),
    _t("adcs_get_current_state_1", OP),
    _t(
        "adcs_save_image_to_sd",
        OP,
        (
            U("Which camera: Camera 1 (0), Camera 2 (1), or Star (2)", 0, 2),
            U(
                "Resolution: 1024x1024 (0), 512x512 (1), 256x256 (2), 128x128 (3), or 64x64 (4)",
                0,
                4,
            ),
        ),
    ),
    _t(
        "adcs_request_commissioning_telemetry",
        OP,
        (
            U("Which commissioning step to request telemetry for (1-18)", 1, 18),
            U("Log number (1 or 2)", 1, 2),
            U("Destination SD card (0 = primary, 1 = secondary)", 0, 1),
        ),
    ),
    _t("adcs_synchronize_unix_time", OP),
    _t("adcs_get_current_unix_time", OP),
    _t(
        "adcs_set_sd_log_config",
        OP,
        (
            U("which_log (1 or 2)", 1, 2),
            H("log_array; bitmasks for log config", exact_len=10),
            U(
                "log_period; period to log data to the SD card; 0 disables logging",
                0,
                U8,
            ),
            U("which_sd; 0 for primary, 1 for secondary", 0, 1),
        ),
    ),
    _t(
        "adcs_get_sd_log_config",
        OP,
        (U("which log to retrieve the configuration for (1 or 2)", 1, 2),),
    ),
    _t("adcs_format_sd", OP),
    _t(
        "adcs_download_index_file",
        OP,
        (
            U("Offset: the index to start reading at (starts at 0)", 0, U16),
            U("Length: the number of files to get (1-32)", 1, 32),
        ),
    ),
    _t(
        "adcs_set_commissioning_modes",
        OP,
        (
            U("Which commissioning step to set the modes for (1-18)", 1, 18),
            U(
                "Timeout in seconds before reverting to no control (0 = indefinite)",
                0,
                U16,
            ),
        ),
    ),
    _t("adcs_erase_sd_file_by_index", OP, (U("Index of the file to erase", 0, U16),)),
    _t("adcs_erase_sd_file_by_checksum", OP, (H(_ADCS_CRC16, exact_len=2),)),
    _t("adcs_exit_bootloader", OP),
    _t(
        "adcs_convert_to_jpg_by_index",
        OP,
        (
            U("Index of the file to convert", 0, U16),
            U(
                "Quality factor (1 is the most compressed and lossy, 100 is the least)",
                1,
                100,
            ),
            U("White balance", 0, U8),
        ),
    ),
    _t(
        "adcs_convert_to_jpg_by_checksum",
        OP,
        (
            H(_ADCS_CRC16, exact_len=2),
            U(
                "Quality factor (1 is the most compressed and lossy, 100 is the least)",
                1,
                100,
            ),
            U("White balance", 0, U8),
        ),
    ),
    _t("adcs_get_wheel_currents", OP),
    _t("adcs_get_cubesense_currents", OP),
    _t("adcs_get_misc_currents", OP),
    _t(
        "log_set_sink_enabled_state",
        OP,
        (
            U(
                "Sink bitmask (1 = UHF radio, 2 = file, 4 = umbilical UART; 15 = all)",
                1,
                _LOG_SINKS,
            ),
            BOOL("Enabled? 0: disable sink, 1: enable sink"),
        ),
    ),
    _t(
        "log_set_system_file_logging_enabled_state",
        OP,
        (
            U("Subsystem bitmask (LOG_SYSTEM_*; 32767 = all)", 1, _LOG_SYSTEMS),
            BOOL("Enabled? 0: disable file logging, 1: enable file logging"),
        ),
    ),
    _t("log_report_all_sink_enabled_states", OP),
    _t("log_report_all_system_file_logging_states", OP),
    _t(
        "log_set_sink_debugging_messages_state",
        OP,
        (
            U(
                "Sink bitmask (1 = UHF radio, 2 = file, 4 = umbilical UART; 15 = all)",
                1,
                _LOG_SINKS,
            ),
            BOOL("State 0: disable debug messages, 1: enable debug messages"),
        ),
    ),
    _t(
        "log_set_system_severity_mask",
        OP,
        (
            U("Subsystem bitmask (LOG_SYSTEM_*; 32767 = all)", 1, _LOG_SYSTEMS),
            U(
                "severity mask (1 = debug, 2 = normal, 4 = warning, 8 = error, 16 = critical)",
                0,
                _LOG_SEVERITIES,
            ),
        ),
    ),
    _t(
        "log_set_system_debugging_messages_state",
        OP,
        (
            U("Subsystem bitmask (LOG_SYSTEM_*; 32767 = all)", 1, _LOG_SYSTEMS),
            BOOL("State 0: disable debug messages, 1: enable debug messages"),
        ),
    ),
    _t(
        "log_report_messages_from_memory",
        OP,
        (
            U("Offset of first log message to report (0 = most recent)", 0, U32),
            U("Number of log messages to report (or 0 for all messages)", 0, U32),
        ),
    ),
    _t(
        "log_report_n_latest_messages_from_memory",
        OP,
        (U("Number of latest log messages to report", 0, U32),),
    ),
    _t("freetos_list_tasks_jsonl", OP),
    _t(
        "freertos_demo_stack_usage",
        TESTING,
        (U("num_bytes - elements to allocate in the VLA", 0, 1_000_000),),
    ),
    _t("eps_watchdog", OP),
    _t("eps_system_reset", EXPERT),
    _t("eps_no_operation", OP),
    _t("eps_cancel_operation", OP),
    _t(
        "eps_switch_to_mode",
        OP,
        (
            S(
                'New mode: "nominal" or "safety" (case-insensitive)',
                choices=("nominal", "safety"),
                whole=True,
            ),
        ),
    ),
    _t(
        "eps_set_channel_enabled",
        OP,
        (
            S("The channel name or number (case-insensitive).", 29, EPS_CHANNELS),
            BOOL("1 to enable (power on), 0 to disable (power off)"),
        ),
    ),
    _t("eps_get_system_status_json", OP),
    _t("eps_get_pdu_overcurrent_fault_state_json", OP),
    _t("eps_get_pbu_abf_placed_state_json", OP),
    _t(
        "eps_get_pdu_data_for_channel_json",
        OP,
        (S("The channel name or number (case-insensitive).", 29, EPS_CHANNELS),),
    ),
    _t("eps_get_pdu_housekeeping_data_eng_json", OP),
    _t("eps_get_pdu_active_channels_data_json", OP),
    _t("eps_get_pdu_active_channels_data_run_avg_json", OP),
    _t("eps_get_pdu_housekeeping_data_run_avg_json", OP),
    _t("eps_get_pbu_housekeeping_data_eng_json", OP),
    _t("eps_get_pbu_housekeeping_data_run_avg_json", OP),
    _t("eps_get_pcu_housekeeping_data_eng_json", OP),
    _t("eps_get_pcu_housekeeping_data_run_avg_json", OP),
    _t("eps_get_piu_housekeeping_data_eng_json", OP),
    _t("eps_get_piu_housekeeping_data_run_avg_json", OP),
    _t("eps_get_enabled_channels_json", OP),
    _t("eps_get_current_battery_percent", OP),
    _t(
        "eps_power_management_set_current_threshold",
        OP,
        (
            S("The channel name or number (case-insensitive).", 29, EPS_CHANNELS),
            U("Threshold current (in mA) to set.", 0, U16),
        ),
    ),
    _t("agenda_fetch_json_grouped", OP),
    _t("agenda_fetch_logged_jsonl", OP),
    _t("agenda_delete_all", OP),
    _t(
        "agenda_delete_by_tssent",
        OP,
        (U("The tssent timestamp of the agenda entry to delete.", 1),),
    ),
    _t(
        "agenda_delete_by_name",
        OP,
        (
            S(
                "The name of the telecommand in the agenda to delete (e.g, hello_world)",
                whole=True,
            ),
        ),
        _check_agenda_delete_by_name,
    ),
    _t(
        "agenda_enqueue_from_file",
        OP,
        (
            PATH("The name of the file to enqueue telecommands from."),
            U("min_tsexec_inclusive - Filter to @tsexec >= value (nominal: 0)"),
            U("max_tsexec_exclusive - Filter to @tsexec < value (0 for no filter)"),
        ),
    ),
    _t(
        "mpi_send_command_get_response_hex",
        OP,
        (
            Arg(
                doc="Hex command + arguments to send to the MPI, INCLUDING 'TC' (0x54 0x43)",
                kind=Kind.HEX,
                min=3,
            ),
        ),
    ),
    _t("mpi_demo_tx_to_mpi", GROUND),
    _t(
        "mpi_set_transceiver_mode",
        OP,
        (
            S(
                'The target mode: "MISO" (from MPI), "MOSI" (to MPI), "DUPLEX"; anything else disables it',
                whole=True,
            ),
        ),
        _check_transceiver_mode,
    ),
    _t("mpi_enable_active_mode", OP, (PATH("File name as a string"),)),
    _t("mpi_disable_active_mode", OP),
    _t(
        "stm32_internal_flash_read",
        EXPERT,
        (
            H("The address to start reading from in hex", 4),
            U("The number of bytes to read", 0, U32),
        ),
    ),
    _t(
        "stm32_internal_flash_write",
        UNSAFE,
        (
            H("Address to start writing from in hex format", 4),
            H("The data to write, up to a page (0x1000 bytes)", 0x1000),
        ),
    ),
    _t(
        "stm32_internal_flash_page_erase",
        UNSAFE,
        (
            U("Flash Bank to erase (1 or 2)", 1, 2),
            U(
                "The starting page to erase (0-255 for bank 1, 256-511 for bank 2)",
                0,
                511,
            ),
            U("The number of pages to erase (1-256)", 1, 256),
        ),
        _check_page_erase,
    ),
    _t(
        "stm32_internal_flash_bank_erase",
        UNSAFE,
        (U("Flash Bank to erase (1 or 2)", 1, 2),),
    ),
    _t("stm32_internal_flash_get_option_bytes", UNSAFE),
    _t("stm32_internal_flash_get_active_flash_bank", UNSAFE),
    _t(
        "stm32_internal_flash_set_active_flash_bank",
        UNSAFE,
        (U("Flash bank whose application to switch to (1 or 2)", 1, 2),),
    ),
    _t(
        "stm32_internal_flash_write_file_to_internal_flash",
        UNSAFE,
        (
            PATH("File name to read from LittleFS"),
            U("Length to read from the file (in bytes; at most 4096)", 0, 4096),
            U("Offset within the file to start reading (in bytes)", 0, U32),
            U("Address in internal flash memory to write to (in base 10)", 0, U32),
        ),
    ),
    _t(
        "stm32_internal_flash_calculate_sha256",
        EXPERT,
        (
            U("Start address in flash memory", 0, U32),
            U("Number of bytes to hash", 0, U32),
        ),
    ),
    _t("ant_reset", OP, (S(_ANT_MCU, 1, ANTENNA_MCUS),)),
    _t("ant_arm_antenna_system", OP, (S(_ANT_MCU, 1, ANTENNA_MCUS),)),
    _t("ant_disarm_antenna_system", OP, (S(_ANT_MCU, 1, ANTENNA_MCUS),)),
    _t(
        "ant_deploy_antenna",
        OP,
        (
            S(_ANT_MCU, 1, ANTENNA_MCUS),
            U("antenna number, 1-4", 1, 4),
            U("Activation time in seconds", 0, U8),
        ),
    ),
    _t(
        "ant_start_automated_antenna_deployment",
        OP,
        (S(_ANT_MCU, 1, ANTENNA_MCUS), U("Activation time in seconds", 0, U8)),
    ),
    _t(
        "ant_deploy_antenna_with_override",
        OP,
        (
            S(_ANT_MCU, 1, ANTENNA_MCUS),
            U("antenna number, 1-4", 1, 4),
            U("Activation time in seconds", 0, U8),
        ),
    ),
    _t("ant_cancel_deployment_system_activation", OP, (S(_ANT_MCU, 1, ANTENNA_MCUS),)),
    _t("ant_measure_temp", OP, (S(_ANT_MCU, 1, ANTENNA_MCUS),)),
    _t("ant_report_deployment_status", OP, (S(_ANT_MCU, 1, ANTENNA_MCUS),)),
    _t(
        "ant_report_antenna_deployment_activation_count",
        OP,
        (S(_ANT_MCU, 1, ANTENNA_MCUS), U("the antenna to check, 1-4", 1, 4)),
    ),
    _t(
        "ant_report_antenna_deployment_activation_time",
        OP,
        (S(_ANT_MCU, 1, ANTENNA_MCUS), U("the antenna to check, 1-4", 1, 4)),
    ),
    _t(
        "obc_read_temperature_complex",
        OP,
        (U("Temperature precision, in bits (9-12)", 9, 12, whole=True),),
    ),
    _t("obc_read_temperature", OP),
    _t("obc_adc_read_vbat_voltage", OP),
    _t("obc_set_stm32_sysclk_to_hse", OP),
    _t(
        "comms_set_rf_switch_control_mode",
        TESTING,
        (
            S(
                'Mode: "toggle_before_beacon" (default), "ant1", "ant2", "adcs", "adcs_flipped" (case-insensitive)',
                choices=RF_SWITCH_MODES,
                whole=True,
            ),
        ),
    ),
    _t("comms_get_rf_switch_info", OP),
    _t(
        "comms_bulk_file_downlink_start",
        OP,
        (
            PATH("File path to downlink as string"),
            U("Start offset in file", 0, U32),
            U(
                "The most bytes to downlink (values over 1 MB, and 0, mean 1 MB)",
                0,
                U32,
            ),
        ),
        _check_bulk_downlink,
    ),
    _t("comms_bulk_file_downlink_pause", OP),
    _t("comms_bulk_file_downlink_resume", OP),
    _t(
        "comms_bulk_uplink_open_file",
        OP,
        (
            PATH("File path as string"),
            S(
                'Mode: "truncate" or "append" (case-insensitive)',
                15,
                ("truncate", "append"),
            ),
        ),
    ),
    _t("comms_bulk_uplink_close_file", OP),
    _t(
        "comms_bulk_uplink_write_bytes_hex",
        OP,
        (H('Hex string (e.g. "DEADBEEF" or "DE AD BE EF")'),),
    ),
    _t("bulkup16", OP, (H('Hex string (e.g. "DEADBEEF" or "DE AD BE EF")'),)),
    _t(
        "comms_bulk_uplink_write_bytes_base64",
        OP,
        (B('Base64 string (e.g. "SGVsbG8=" is ASCII "Hello")'),),
    ),
    _t("bulkup64", OP, (B('Base64 string (e.g. "SGVsbG8=" is ASCII "Hello")'),)),
    _t(
        "comms_bulk_uplink_seek", OP, (U("New byte offset from start of file", 0, U32),)
    ),
    # Into a 128-byte buffer with a "\n" appended.
    _t(
        "gnss_send_cmd_ascii",
        OP,
        (S('Command to send to the GNSS, e.g. "log bestxyza once"', 126, whole=True),),
    ),
    _t(
        "gnss_send_cmd_ascii_get_response_hex",
        OP,
        (S('Command to send to the GNSS, e.g. "log bestxyzb once"', 126, whole=True),),
    ),
    _t("gnss_enable_firehose_storage_mode", OP, (PATH("File name as a string"),)),
    _t("gnss_disable_firehose_storage_mode", OP),
    _t("camera_setup", OP),
    _t("camera_test", EXPERT),
    _t(
        "camera_change_baud_rate",
        EXPERT,
        (
            S(
                "Baud rate to change to: one of "
                + ", ".join(map(str, CAMERA_BAUD_RATES)),
                choices=tuple(map(str, CAMERA_BAUD_RATES)),
                whole=True,
            ),
        ),
    ),
    _t(
        "camera_capture",
        OP,
        (
            S("filename to save the image to (at most 31 chars)", 31),
            S(
                "lighting mode: d (daylight), m (medium), n (night), s (solar sail)",
                1,
                CAMERA_LIGHTING,
            ),
        ),
    ),
    _t(
        "boom_deploy_timed",
        EXPERT,
        (
            U(
                "Which boom deployment channel (1=CTRL_1 or 2=CTRL_2), or 0 for both",
                0,
                2,
            ),
            U("Duration (milliseconds), at most 14100", 0, 14100),
        ),
    ),
    _t("boom_self_check", OP),
)

TELECOMMANDS: Final[dict[str, Telecommand]] = {t.name: t for t in _TABLE}
