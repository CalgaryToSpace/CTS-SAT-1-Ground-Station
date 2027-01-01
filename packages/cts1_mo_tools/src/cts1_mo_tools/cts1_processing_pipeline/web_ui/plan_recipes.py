"""Recipes: named sets of Plan page commands to add to a pass at once.

A recipe row is a command's fields (as `plan_ops.FIELD_DEFAULTS`), its
tsexec times relative to the uplink pass ("LOS + 50s"), "0" (at once) or
blank (to fill in). Its telecommand may hold placeholders, filled in when
it's added:

* `{tsexec:FORMAT}`: the row's tsexec Start (or, if none, the pass's LOS)
  as `strftime` formats it -- e.g. `{tsexec:%Y-%m}` for its month. A row's
  `placeholders_at` (a time like tsexec's, not a command field) is used
  instead, if set: e.g. to name another row's file in an Interval row.
* `{prev_month}`: the month before that, as "YYYY-MM".
* `{tle_params}`: the latest TLE, as `CTS1+adcs_set_sgp4_orbit_params`'
  arguments.

Built-in ones are `BUILTIN_RECIPES`; operators save more in the plan's
database (`PlanOpsStore.save_recipe`).
"""

from __future__ import annotations

__all__ = [
    "BUILTIN_RECIPES",
    "format_los_offset",
    "recipe_rows",
]

import re
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Final

from . import plan_ops

if TYPE_CHECKING:
    from collections.abc import Callable


def _single(start: str, telecommand: str, notes: str = "") -> dict[str, str]:
    return {
        "mode": "Single",
        "tsexec_start": start,
        "telecommand": f"CTS1+{telecommand}",
        "repeat": "1",
        "random": "5",
        "notes": notes,
    }


def _interval(
    telecommand: str, notes: str = "", placeholders_at: str = ""
) -> dict[str, str]:
    """An Interval row, its times (tsexec and Interval) left to fill in."""
    return {
        "mode": "Interval",
        "telecommand": f"CTS1+{telecommand}",
        "repeat": "",
        "random": "",
        "notes": notes,
        "placeholders_at": placeholders_at,
    }


# The MPI ops recipe's data file, named for when mpi_enable_active_mode runs.
_MPI_FILE_AT = "LOS + 9m"  # `plan_ops.ADCS_SETTLE_SEC` after the first angles.
_MPI_FILE = "mpi_data/{tsexec:%Y-%m/%Y-%m-%d_%H%M%SZ}.mpi"


BUILTIN_RECIPES: Final[list[dict[str, Any]]] = [
    {
        "name": "After OBC or EPS reboot: restore OBC settings",
        "notes": "Settings to restore after the OBC restarts.",
        "rows": [
            _single(
                "0",
                "config_set_int_var(TCMD_require_unique_tssent,1)",
                "Prevent double execution of commands",
            ),
            _single(
                "LOS + 40s",
                "config_set_int_var(COMMS_bulk_downlink_delay_per_packet_ms,250)",
                "Set bulk downlink delay per packet to 250 ms",
            ),
            _single(
                "LOS + 50s",
                "exec_blob_from_fs(blobs/extended_beacon_v7.blob,0,9000;8)",
                "Re-enable extended beacon",
            ),
            _single(
                "LOS + 1m",
                "exec_blob_from_fs(blobs/gnss_bestxyzb_ring_v2.blob,0,8000;8;TRACK_MPI)",
                "Enable GNSS ring blob",
            ),
            _single(
                "LOS + 1m 10s",
                "config_set_int_var(STM32_system_reset_interval_sec,1296000)",
                "Set to 15 days max uptime",
            ),
            _single(
                "LOS + 1m 20s",
                "config_set_int_var(MPI_max_temperature_shutoff_celcius,0)",
                "Disable buggy safety check",
            ),
            _single(
                "LOS + 1m 30s",
                "obc_set_stm32_sysclk_to_hse()",
                "Switch to higher-accuracy system clock",
            ),
            *(
                _single(
                    at,
                    "exec_blob_from_fs(blobs/enable_ax100_uart_fifo_v1.blob,0,0)",
                    "Enable AX100 UART FIFO",
                )
                for at in ("LOS + 1m 40s", "LOS + 1m 50s")
            ),
        ],
    },
    {
        "name": "After EPS reboot: ADCS back to controlled",
        "notes": (
            "Detumbles for 6 h, then Y-Thomson, then Y-Momentum control. Starts "
            "at LOS + 5m 50s, after the 'After OBC or EPS reboot' recipe's commands."
        ),
        "rows": [
            _single("LOS + 5m 50s", "adcs_set_run_mode(1)", "Enable ADCS usage"),
            _single(
                "LOS + 6m 50s",
                "adcs_set_power_control(1,1,0,0,0,1,1,1,0,0)",
                "Main power + 3 reaction wheels",
            ),
            _single(
                "LOS + 7m 50s",
                "adcs_synchronize_unix_time()",
                "Set the ADCS time (important for orbit propagation)",
            ),
            _single(
                "LOS + 8m 50s",
                "adcs_set_sgp4_orbit_params({tle_params})",
                "Set TLE (the latest, filled in when added)",
            ),
            _single(
                "LOS + 9m 50s",
                "adcs_attitude_estimation_mode(2)",
                "Magnetometer rate filter",
            ),
            _single(
                "LOS + 10m 50s",
                "adcs_attitude_control_mode(1,0)",
                "Indefinite detumbling control (6h)",
            ),
            _single(
                "LOS + 6h 11m 50s",
                "adcs_attitude_control_mode(2,0)",
                "Indefinite Y-Thomson control",
            ),
            _single(
                "LOS + 6h 41m 50s",
                "adcs_attitude_estimation_mode(6)",
                "MEMS + EKF full-attitude estimation (prep for full control in "
                "next pass)",
            ),
            _single(
                "LOS + 9h 41m 50s",
                "adcs_attitude_control_mode(3,0)",
                "Indefinite initial Y-Momentum control (which transitions "
                "naturally into Mode 4)",
            ),
        ],
    },
    {
        "name": "Periodic upkeep: new TLE",
        "notes": (
            "Refreshes the ADCS's orbit (the latest TLE, filled in when added) "
            "and its clock, so its propagation doesn't drift. Starts at LOS + "
            "2m, after the 'After OBC or EPS reboot' recipe's commands."
        ),
        "rows": [
            _single(
                "LOS + 2m",
                "adcs_synchronize_unix_time()",
                "Set the ADCS time (important for orbit propagation)",
            ),
            _single(
                "LOS + 3m",
                "adcs_set_sgp4_orbit_params({tle_params})",
                "Set TLE (the latest, filled in when added)",
            ),
        ],
    },
    {
        "name": "Fortnightly stats and healthchecks",
        "notes": (
            "Do around the 1st and 15th of each month. Set each row's tsexec "
            "Start, End and Interval. Also: inspect the first large file for "
            "corruption, and delete any unnecessary/accidental files."
        ),
        "rows": [
            _interval("fs_list_directory_json(/,0,0)"),
            _interval("fs_get_filesystem_stats_json()", "Pct Used"),
            _interval("fs_list_directory_json(mpi_data,0,0)"),
            _interval("fs_list_directory_json(camera,0,0)"),
            _interval(
                "fs_list_directory_json(mpi_data/{prev_month},0,0)", "Last month"
            ),
            _interval(
                "fs_list_directory_json(mpi_data/{tsexec:%Y-%m},0,0)", "This month"
            ),
            _interval("fs_list_directory_json(camera/{prev_month},0,25)", "Last month"),
            _interval(
                "fs_list_directory_json(camera/{tsexec:%Y-%m},0,25)", "This month"
            ),
            _interval(
                "stm32_internal_flash_calculate_sha256(134217728,308432)",
                "Inspect firmware for corruption",
            ),
        ],
    },
    {
        "name": "MPI ops with attitude operation(s) within",
        "notes": (
            "Shift it so mpi_enable_active_mode runs when wanted: unshifted, "
            f"it's at {_MPI_FILE_AT}. Then set the analysis and downlink rows' "
            "tsexec Start, End and Interval."
        ),
        "rows": [
            _single("LOS + 50s", "adcs_attitude_control_mode(5,0)"),
            _single("LOS + 1m", "adcs_set_commanded_attitude_angles(0,0,0)"),
            _single("LOS + 8m 15s", "eps_set_channel_enabled(mpi_5v,1)"),
            _single("LOS + 8m 30s", "eps_set_channel_enabled(mpi_12v,1)"),
            _single(
                "LOS + 8m 45s",
                "mpi_send_command_get_response_hex(54 43 05 03 E8)",
                "Integration mode 1000 (0x03E8)",
            ),
            _single(_MPI_FILE_AT, f"mpi_enable_active_mode({_MPI_FILE})"),
            _single("LOS + 9m 10s", "adcs_set_commanded_attitude_angles(0,-60,0)"),
            _single("LOS + 10m 10s", "adcs_set_commanded_attitude_angles(0,0,0)"),
            _single("LOS + 10m 40s", "mpi_disable_active_mode()"),
            _single("LOS + 11m 40s", "adcs_attitude_control_mode(6,0)"),
            _interval(
                f"exec_blob_from_fs(blobs/analyze_mpi_data_v2.blob,0,{_MPI_FILE})",
                "Analyze the MPI data",
                _MPI_FILE_AT,
            ),
            _interval(
                "exec_blob_from_fs(blobs/bulk_downlink_start_v3.blob,0,"
                f"{_MPI_FILE};0;0)",
                "Downlink the MPI data",
                _MPI_FILE_AT,
            ),
        ],
    },
]


def format_los_offset(t: datetime, los: datetime) -> str:
    """`t` as "LOS + 1h 2m 3s" (or "LOS - 30s"), to the second."""
    seconds = round((t - los).total_seconds())
    sign, seconds = ("-" if seconds < 0 else "+"), abs(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = [f"{n}{u}" for n, u in ((hours, "h"), (minutes, "m")) if n]
    if seconds or not parts:
        parts.append(f"{seconds}s")
    return f"LOS {sign} {' '.join(parts)}"


_PLACEHOLDER = re.compile(r"\{(tsexec:[^}]*|prev_month|tle_params)\}")


def recipe_rows(
    recipe: dict[str, Any],
    aos: datetime | None,
    los: datetime | None,
    *,
    shift_sec: float = 0,
    tle_params: Callable[[], str],
) -> list[dict[str, str]]:
    """`recipe`'s rows as commands for the pass with `aos` and `los`: times
    resolved (then moved `shift_sec` later), placeholders filled in.

    Raises:
        ValueError: If a relative time has no pass, or can't be read.
    """

    def _resolve(text: str) -> str:
        """A recipe time as stored, shifted (blank, "0" and "past" as they are)."""
        text = plan_ops.resolve_pass_time(text, aos, los)
        if text.strip() in {"", "0", "past"}:
            return text
        return plan_ops.format_time(
            plan_ops.parse_stored_time(text) + timedelta(seconds=shift_sec)
        )

    rows: list[dict[str, str]] = []
    for row in recipe["rows"]:
        command = {f: str(row.get(f, d)) for f, d in plan_ops.FIELD_DEFAULTS.items()}
        for field in ("tsexec_start", "tsexec_end"):
            command[field] = _resolve(command[field])
        at = _resolve(row.get("placeholders_at", "")).strip()
        at = at if at not in {"", "0", "past"} else command["tsexec_start"].strip()
        when = plan_ops.parse_stored_time(at) if at not in {"", "0", "past"} else los

        def _fill(m: re.Match[str], when: datetime | None = when) -> str:
            if m[1] == "tle_params":
                return tle_params()
            if when is None:
                msg = f"{m[0]} needs a tsexec Start or an uplink pass."
                raise ValueError(msg)
            if m[1] == "prev_month":
                return (when.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
            return when.strftime(m[1].removeprefix("tsexec:"))

        command["telecommand"] = _PLACEHOLDER.sub(_fill, command["telecommand"])
        rows.append(command)
    return rows
