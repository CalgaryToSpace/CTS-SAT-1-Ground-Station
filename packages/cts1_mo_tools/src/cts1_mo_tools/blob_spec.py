"""The arguments each blob takes: the last argument of
`exec_blob_from_fs(blobs/NAME.blob,0,ARGS)`, fields split by `;`.

Source: CTS-SAT-1-OBC-Firmware's `docs/Mission_Operations/Blobs_List.md`.
"""

from __future__ import annotations

__all__ = ["BLOBS", "check_blob_args", "usage"]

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
    lo: int | None = None
    hi: int | None = None
    choices: tuple[str, ...] = ()
    """For "choice": the allowed values (case-insensitive), "|"-joinable
    when `flags`."""
    flags: bool = False


@dataclass(frozen=True)
class Blob:
    fields: tuple[Field, ...] = ()
    optional: int = 0
    """How many of the last `fields` can be left out."""
    kwargs: tuple[Field, ...] = ()
    """`name=value` fields allowed after the positional ones."""
    any_args: bool = False
    check: Callable[[list[str]], list[Issue]] | None = None


def _u(name: str, lo: int | None = None, hi: int | None = None) -> Field:
    return Field(name, "uint", lo, hi)


def _path(name: str) -> Field:
    return Field(name, "str")


def _choice(name: str, *choices: str, flags: bool = False) -> Field:
    return Field(name, "choice", choices=choices, flags=flags)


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
    (_u("interval_ms"), _u("history_count")),
    optional=1,
    kwargs=(_u("mpi_interval_ms"),),
    check=_check_extended_beacon,
)
_GNSS_RING_FLAGS: Final = ("STOP", "FAKE", "TRACK_MPI", "NO_EPS_CTRL", "GOOD_ONLY")
_GNSS_RING_V2: Final = Blob(
    (_u("interval"), _u("downlink_n"), _choice("flags", *_GNSS_RING_FLAGS, flags=True)),
    optional=1,
)
_ZERO: Final = Blob((_u("0", 0, 0),))
_MPI_ANALYSIS: Final = Blob(
    (_path("file_path"),), kwargs=(_u("strong_threshold_dn"), _u("warmup_frames"))
)
_BULK_DOWNLINK: Final = Blob((_path("file_path"), _u("offset"), _u("count")))

BLOBS: Final[dict[str, Blob]] = {
    "hello_world_v1": Blob(any_args=True),
    "copy_file_v1": Blob(
        (_path("in_path"), _path("out_path"), _u("offset"), _u("count"))
    ),
    "bulk_downlink_start_v2": _BULK_DOWNLINK,
    "bulk_downlink_start_v3": _BULK_DOWNLINK,
    **{f"extended_beacon_v{n}": _EXTENDED_BEACON for n in range(2, 7)},
    "adcs_get_latest_sd_file_v1": _ZERO,
    "adcs_get_latest_sd_file_v2": _ZERO,
    "force_eps_watchdog_reset_v1": _ZERO,
    "enable_ax100_uart_fifo_v1": _ZERO,
    "gnss_bestxyzb_ring_v1": Blob((_u("interval"), _u("downlink_n"))),
    "gnss_bestxyzb_ring_v2": _GNSS_RING_V2,
    "gnss_bestxyzb_ring_v3-dev": _GNSS_RING_V2,
    "get_file_map_v1": Blob(
        (_path("file_path"),),
        kwargs=(_u("minimum_null_length"), _u("crc16_chunk_size")),
    ),
    "get_stored_beacons_v1": Blob(
        (_choice("filter", "MPI_POWERED", "MPI_ACTIVE", "ALL"),),
        kwargs=(_u("start_unix_ms"), _u("end_unix_ms"), _u("max_count")),
    ),
    "recover_i2c_v1": Blob(
        (
            _u("bus", 1, 4),
            _choice(
                "mode",
                "INFO_ONLY",
                "ENSURE_RECOVERED",
                "FORCE_RECOVER",
                "FORCE_BUS_CLEAR",
            ),
        )
    ),
    "analyze_mpi_data_v1": _MPI_ANALYSIS,
    "analyze_mpi_data_v2": _MPI_ANALYSIS,
    "adcs_tweak_config_v1": Blob(
        (
            _u("command_id_set", 0, 127),
            _u("command_id_get", 128, 255),
            _u("parameters_length_bytes", 1, 512),
            _u("field_to_update_offset_bits"),
            _u("field_to_update_length_bits"),
            _choice("field_to_update_new_value_encoding", "int", "float", "hex"),
            _path("field_to_update_new_value"),
        ),
        check=_check_tweak_config,
    ),
    "camera_capture_v2": Blob(
        (_path("img_file_path"), _choice("lighting_mode", "d", "m", "n", "s"))
    ),
}


def _check_field(spec: Field, value: str) -> list[Issue]:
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
    blob = BLOBS.get(name)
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
        for i in _check_field(spec, v)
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
            issues += _check_field(known[key], value)
    if not issues and blob.check:
        issues = blob.check(positional)
    return issues


def usage(blob_path: str) -> str | None:
    """The blob at `blob_path`'s argument format, like "bus;mode" (None if
    it's not a known blob)."""
    blob = BLOBS.get(PurePosixPath(blob_path.strip()).name.removesuffix(".blob"))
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
        + "".join(f"[;{f.name}=N]" for f in blob.kwargs)
    )
