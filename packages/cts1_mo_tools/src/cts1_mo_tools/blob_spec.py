"""The arguments each blob takes: the last argument of
`exec_blob_from_fs(blobs/NAME.blob,0,ARGS)`, fields split by `;`.

Source: CTS-SAT-1-OBC-Firmware's `docs/Mission_Operations/Blobs_List.md`.
"""

from __future__ import annotations

__all__ = [
    "BLOBS",
    "Blob",
    "Field",
    "check_blob_args",
    "check_field",
    "compose_args",
    "find",
    "parse_args",
    "usage",
]

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final

from cts1_mo_tools.telecommand_spec import Issue

if TYPE_CHECKING:
    from collections.abc import Callable

_UINT_RE: Final = re.compile(r"\d{1,19}")


@dataclass(frozen=True)
class Field:
    name: str
    kind: str = "uint"  # "uint", "str" or "choice"
    doc: str = ""
    lo: int | None = None
    hi: int | None = None
    choices: tuple[str, ...] = ()
    """For "choice": the allowed values (case-insensitive), "|"-joinable
    when `flags`."""
    flags: bool = False


@dataclass(frozen=True)
class Blob:
    doc: str
    fields: tuple[Field, ...] = ()
    optional: int = 0
    """How many of the last `fields` can be left out."""
    kwargs: tuple[Field, ...] = ()
    """`name=value` fields allowed after the positional ones."""
    any_args: bool = False
    check: Callable[[list[str]], list[Issue]] | None = None


def _u(name: str, doc: str = "", lo: int | None = None, hi: int | None = None) -> Field:
    return Field(name, "uint", doc, lo, hi)


def _path(name: str, doc: str = "") -> Field:
    return Field(name, "str", doc)


def _choice(name: str, doc: str, *choices: str, flags: bool = False) -> Field:
    return Field(name, "choice", doc, choices=choices, flags=flags)


def _check_extended_beacon(fields: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    if fields[0].isdigit() and 0 < int(fields[0]) < 2500:  # noqa: PLR2004
        issues.append(Issue.warning(f"interval_ms {fields[0]} is raised to 2500"))
    if len(fields) > 1 and fields[1].isdigit() and int(fields[1]) > 50:  # noqa: PLR2004
        issues.append(Issue.warning(f"history_count {fields[1]} is lowered to 50"))
    return issues


def _check_tweak_config(fields: list[str]) -> list[Issue]:
    _, _, length, offset, bits, encoding, value = fields
    issues: list[Issue] = []
    if not (length.isdigit() and offset.isdigit() and bits.isdigit()):
        return issues  # The field checks report these.
    if int(offset) % 8 or int(bits) % 8 or int(bits) == 0:
        issues.append(
            Issue.error(
                "field offset and length (in bits) must be multiples of 8, length not 0"
            )
        )
    elif int(offset) + int(bits) > int(length) * 8:
        issues.append(Issue.error("the field runs past the end of the config frame"))
    value_ok = {
        "int": re.fullmatch(r"-?\d+", value),
        "float": re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", value),
        "hex": re.fullmatch(r"([0-9A-Fa-f]{2}[ _]*)+", value),
    }.get(encoding.lower())
    if not value_ok:
        issues.append(Issue.error(f"{value!r} isn't a valid {encoding} value"))
    elif encoding.lower() == "float" and int(bits) not in (32, 64):
        issues.append(Issue.error("a float field must be 32 or 64 bits long"))
    elif (
        encoding.lower() == "hex" and len(re.sub(r"[ _]", "", value)) != int(bits) // 4
    ):
        issues.append(
            Issue.error(f"the hex value must be exactly {int(bits) // 8} bytes")
        )
    return issues


_EXTENDED_BEACON: Final = Blob(
    "Sends a beacon with extra telemetry, and downlinks stored beacon history;"
    " re-runs itself at the interval.",
    (
        _u("repeat_interval_ms", "0 = run once; else at least 2500"),
        _u("history_count", "stored beacons to downlink per run (default 0, max 50)"),
    ),
    optional=1,
    kwargs=(_u("mpi_interval_ms", "interval while the MPI is sensing (default 1500)"),),
    check=_check_extended_beacon,
)
_EXTENDED_BEACON_V7: Final = Blob(
    _EXTENDED_BEACON.doc + " Also repairs a stuck I2C1 bus at the start of each run.",
    _EXTENDED_BEACON.fields,
    _EXTENDED_BEACON.optional,
    (
        *_EXTENDED_BEACON.kwargs,
        _u(
            "mpi_history_count",
            "beacons a history run extends to once it reaches MPI-sensing ones"
            " (default 30, max 50)",
        ),
    ),
    check=_check_extended_beacon,
)
_GNSS_RING_FLAGS: Final = ("STOP", "FAKE", "TRACK_MPI", "NO_EPS_CTRL", "GOOD_ONLY")
_GNSS_RING_V2: Final = Blob(
    "Keeps a ring of GNSS BESTXYZB fixes, downlinking a random run of them each"
    " time it re-runs itself.",
    (
        _u("repeat_interval_ms", "re-run interval (at least 1100)"),
        _u("downlink_n", "extra consecutive samples to send after a random one"),
        _choice("flags", "any combination", *_GNSS_RING_FLAGS, flags=True),
    ),
    optional=1,
)
_ZERO: Final = (_u("placeholder", "not used: always 0", 0, 0),)
_MPI_ANALYSIS: Final = Blob(
    "Summarizes an MPI data file on-orbit (hashes, frames, time range, likely ion"
    " signals), to decide whether to downlink it.",
    (_path("file_path", "MPI data file"),),
    kwargs=(
        _u("strong_threshold_dn", "min mean residual of a strong frame (default 100)"),
        _u("warmup_frames", "frames to skip at the start (default 80)"),
    ),
)
_BULK_DOWNLINK: Final = Blob(
    "Downlinks part of a file (replaces the buggy comms_bulk_file_downlink_start).",
    (
        _path("file_path", "file to downlink"),
        _u("start_offset", "first byte"),
        _u("byte_count", "bytes to send"),
    ),
)

BLOBS: Final[dict[str, Blob]] = {
    "hello_world_v1": Blob("Prints back 'Hello world from blob'.", any_args=True),
    "copy_file_v1": Blob(
        "Copies part of a file into a new file.",
        (
            _path("in_path", "file to copy from"),
            _path("out_path", "new file"),
            _u("start_offset", "first byte to copy"),
            _u("byte_count", "bytes to copy"),
        ),
    ),
    "bulk_downlink_start_v2": _BULK_DOWNLINK,
    "bulk_downlink_start_v3": _BULK_DOWNLINK,
    **{f"extended_beacon_v{n}": _EXTENDED_BEACON for n in range(2, 7)},
    "extended_beacon_v7": _EXTENDED_BEACON_V7,
    **{
        f"adcs_get_latest_sd_file_v{n}": Blob(
            "Copies the latest ADCS SD card file into ADCS/, then downlinks it.", _ZERO
        )
        for n in (1, 2)
    },
    "force_eps_watchdog_reset_v1": Blob(
        "Stalls the OBC for 6 minutes, so the EPS watchdog should power-cycle the"
        " whole satellite.",
        _ZERO,
    ),
    "enable_ax100_uart_fifo_v1": Blob(
        "Enables the AX100 UART's FIFO (disabled at boot by mistake).", _ZERO
    ),
    "gnss_bestxyzb_ring_v1": Blob(
        "Keeps a ring of GNSS BESTXYZB fixes, downlinking random ones each time it"
        " re-runs itself.",
        (
            _u("repeat_interval_ms", "0 = run once; else at least 1100"),
            _u("downlink_n", "random samples to downlink per run"),
        ),
    ),
    "gnss_bestxyzb_ring_v2": _GNSS_RING_V2,
    "gnss_bestxyzb_ring_v3-dev": _GNSS_RING_V2,
    "get_file_map_v1": Blob(
        "Maps a file (hashes, runs of null bytes, per-chunk CRC16s), to find the"
        " parts of a partial up/downlink that are wrong or empty.",
        (_path("file_path", "file to map"),),
        kwargs=(
            _u("minimum_null_length", "shortest null run to report (default 40)"),
            _u("crc16_chunk_size", "bytes per CRC16 (default: 16 chunks, max 64)"),
        ),
    ),
    "get_stored_beacons_v1": Blob(
        "Downlinks the stored beacons (from extended_beacon_v6+) matching a filter;"
        " stops after 50 s.",
        (
            _choice(
                "filter",
                "MPI channel on; MPI sensing; or all",
                "MPI_POWERED",
                "MPI_ACTIVE",
                "ALL",
            ),
        ),
        kwargs=(
            _u("start_unix_ms", "only beacons at or after this"),
            _u("end_unix_ms", "only beacons before this"),
            _u("max_count", "most beacons to send (default 300)"),
        ),
    ),
    "recover_i2c_v1": Blob(
        "Diagnoses and recovers a stuck I2C bus without rebooting the OBC.",
        (
            _u("bus", "1=stack/AX100/ADCS, 2=antenna A, 3=antenna B, 4=temp", 1, 4),
            _choice(
                "mode",
                "INFO_ONLY just reports",
                "INFO_ONLY",
                "ENSURE_RECOVERED",
                "FORCE_RECOVER",
                "FORCE_BUS_CLEAR",
            ),
        ),
    ),
    "analyze_mpi_data_v1": _MPI_ANALYSIS,
    "analyze_mpi_data_v2": _MPI_ANALYSIS,
    "adcs_tweak_config_v1": Blob(
        "Changes one field of an ADCS config frame (read, modify, write, verify)."
        " Doesn't save the config to the ADCS's flash.",
        (
            _u("command_id_set", "ADCS telecommand ID that sets the frame", 0, 127),
            _u("command_id_get", "ADCS telemetry ID that gets it", 128, 255),
            _u("parameters_length_bytes", "frame length", 1, 512),
            _u("field_to_update_offset_bits", "a multiple of 8"),
            _u("field_to_update_length_bits", "a multiple of 8"),
            _choice(
                "field_to_update_new_value_encoding",
                "how the new value is written",
                "int",
                "float",
                "hex",
            ),
            _path("field_to_update_new_value", "hex: little-endian, as in the frame"),
        ),
        check=_check_tweak_config,
    ),
    "camera_capture_v2": Blob(
        "Takes a photo (fixes camera_capture's early ends), also saving a .jpg with"
        " metadata. Run camera_setup first.",
        (
            _path("img_file_path", "where to save the .img"),
            _choice(
                "lighting_mode",
                "daylight, medium, night, solar sail",
                "d",
                "m",
                "n",
                "s",
            ),
        ),
    ),
    "camera_capture_v3": Blob(
        "Takes a photo, saving a .jpg with metadata (the .img deleted if all went"
        " well). Runs camera_setup itself if the camera's off; leaves it on while"
        " more captures are pending (unless a camera_setup comes first).",
        (
            _path("img_file_path", "where to save the .img (or the .jpg)"),
            _choice(
                "lighting_mode",
                "daylight, medium, night, solar sail",
                "d",
                "m",
                "n",
                "s",
            ),
        ),
        kwargs=(
            _choice(
                "power_after",
                "camera power after: auto (on if captures are pending)",
                "auto",
                "on",
                "off",
            ),
            _choice("keep_img", "keep the raw .img (default false)", "true", "false"),
        ),
    ),
}


def find(blob_path: str) -> Blob | None:
    """The blob at `blob_path` (None if not a known one)."""
    return BLOBS.get(PurePosixPath(blob_path.strip()).name.removesuffix(".blob"))


def parse_args(blob: Blob, args: str) -> dict[str, str]:
    """`args` as each of `blob`'s fields' values, by name (`compose_args`'
    inverse; unreadable extra fields go in the last positional one)."""
    kwarg_names = {f.name for f in blob.kwargs}
    positional: list[str] = []
    values: dict[str, str] = {}
    for part in args.split(";") if args else []:
        key, eq, value = part.partition("=")
        if eq and key in kwarg_names:
            values[key] = value
        else:
            positional.append(part)
    if blob.fields:
        n = len(blob.fields)
        positional[n - 1 :] = (
            [";".join(positional[n - 1 :])] if positional[n - 1 :] else []
        )
        values |= {f.name: v for f, v in zip(blob.fields, positional, strict=False)}
    return values


def compose_args(blob: Blob, values: dict[str, str]) -> str:
    """`blob`'s argument string, from each field's value (by name): blank
    trailing optional fields left out, and blank options too."""
    positional = [values.get(f.name, "").strip() for f in blob.fields]
    n_required = len(blob.fields) - blob.optional
    while len(positional) > n_required and not positional[-1]:
        positional.pop()
    options = [
        f"{f.name}={value}"
        for f in blob.kwargs
        if (value := values.get(f.name, "").strip())
    ]
    return ";".join(positional + options)


def check_field(spec: Field, value: str) -> list[Issue]:
    """The problems with `value` for the blob field `spec`."""
    where = f"blob arg {spec.name!r}"
    if spec.kind == "uint":
        if not _UINT_RE.fullmatch(value):
            return [Issue.error(f"{where}: {value!r} isn't an unsigned integer")]
        if (spec.lo is not None and int(value) < spec.lo) or (
            spec.hi is not None and int(value) > spec.hi
        ):
            return [Issue.error(f"{where}: {value} isn't in {spec.lo}..{spec.hi}")]
    elif spec.kind == "choice":
        allowed = {c.lower() for c in spec.choices}
        values = value.split("|") if spec.flags else [value]
        if bad := [v for v in values if v.lower() not in allowed]:
            return [
                Issue.error(
                    f"{where}: {', '.join(bad)} isn't one of {'/'.join(spec.choices)}"
                )
            ]
    elif not value:
        return [Issue.error(f"{where} is empty")]
    return []


def check_blob_args(blob_path: str, args: str) -> list[Issue]:
    """The problems with running the blob at `blob_path` with `args`."""
    name = PurePosixPath(blob_path).name.removesuffix(".blob")
    blob = find(blob_path)
    if blob is None:
        return [
            Issue.warning(f"unknown blob {name!r}, so its arguments aren't checked")
        ]
    if blob.any_args:
        return []
    fields = args.split(";")
    positional = [f for f in fields if not (blob.kwargs and "=" in f)]
    kwargs = fields[len(positional) :]
    n_max = len(blob.fields)
    n_min = n_max - blob.optional
    if positional != fields[: len(positional)]:
        return [Issue.error("blob args: name=value fields must come after the others")]
    if not n_min <= len(positional) <= n_max:
        want = str(n_max) if n_min == n_max else f"{n_min}-{n_max}"
        names = ";".join(f.name for f in blob.fields)
        return [
            Issue.error(
                f"{name} takes {want} args, ';'-separated ({names}):"
                f" got {len(positional)}"
            )
        ]
    issues = [
        i
        for spec, v in zip(blob.fields, positional, strict=False)
        for i in check_field(spec, v)
    ]
    known = {f.name: f for f in blob.kwargs}
    for kwarg in kwargs:
        key, _, value = kwarg.partition("=")
        if key not in known:
            issues.append(
                Issue.error(
                    f"{name} has no {key!r} option (it has: {', '.join(known)})"
                )
            )
        else:
            issues += check_field(known[key], value)
    if not issues and blob.check:
        issues = blob.check(positional)
    return issues


def usage(blob_path: str) -> str | None:
    """The blob at `blob_path`'s argument format, like "bus;mode" (None if
    it's not a known blob)."""
    blob = find(blob_path)
    if blob is None:
        return None
    if blob.any_args:
        return "anything"

    def _name(f: Field) -> str:
        return f"{f.name}={'|'.join(f.choices)}" if f.choices else f.name

    n_required = len(blob.fields) - blob.optional
    return (
        ";".join(map(_name, blob.fields[:n_required]))
        + "".join(f"[;{_name(f)}]" for f in blob.fields[n_required:])
        + "".join(f"[;{_name(f) if f.choices else f'{f.name}=N'}]" for f in blob.kwargs)
    )
