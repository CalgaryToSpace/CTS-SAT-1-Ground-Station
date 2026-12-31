"""The planner's telecommand builder: a field per argument (as in the ground
support terminal), picklists where the firmware takes one of a few values,
and the whole command checked by `cts1_validate_agenda` as it's built."""

from __future__ import annotations

__all__ = [
    "BUILT_FIELDS",
    "arg_default",
    "arg_hint",
    "arg_picklist",
    "blob_field_hint",
    "blob_field_picklist",
    "build_row",
    "check_arg",
    "compose",
    "config_badges",
    "parse",
    "readiness_badges",
]

import re
from typing import TYPE_CHECKING, Any, Final

from cts1_mo_tools import blob_spec
from cts1_mo_tools.cts1_processing_pipeline.web_ui import plan_ops
from cts1_mo_tools.cts1_validate_agenda import check_arg
from cts1_mo_tools.telecommand_spec import (
    CONFIG_DEFAULTS,
    TELECOMMANDS,
    Arg,
    Kind,
    Readiness,
)

if TYPE_CHECKING:
    from datetime import datetime

PICKLIST_MAX: Final = 16
"""Whole-number args with at most this many values get a picklist."""


READINESS_BADGES: Final = {
    Readiness.RECOVERY_OR_EXPERT: "expert",
    Readiness.FLIGHT_TESTING: "flight testing",
    Readiness.GROUND_USAGE_ONLY: "ground only",
    Readiness.HIGH_RISK_AND_UNSAFE: "high risk",
}


def readiness_badges() -> dict[str, str]:
    """Each telecommand not for operation -> a short word for its readiness."""
    return {
        name: READINESS_BADGES[t.readiness]
        for name, t in TELECOMMANDS.items()
        # As the validator: exec_blob_from_fs runs operational blobs.
        if t.readiness != Readiness.OPERATION and name != "exec_blob_from_fs"
    }


def config_badges() -> dict[str, str]:
    """Each config variable -> its default value, for a badge."""
    return {name: f"default: {value}" for name, value in CONFIG_DEFAULTS.items()}


def arg_picklist(name: str, index: int, arg: Arg) -> tuple[list[str], bool] | None:
    """The values to pick `name`'s arg `index` from, and whether others can be
    typed in; None for a free-text field."""
    if name == "exec_blob_from_fs" and index == 0:
        return [f"blobs/{blob}.blob" for blob in blob_spec.BLOBS], True
    if name == "agenda_delete_by_name":
        return sorted(TELECOMMANDS), False
    if arg.choices:
        return list(arg.choices), False
    if (
        arg.kind == Kind.UINT
        and arg.min is not None
        and arg.max is not None
        and arg.max - arg.min < PICKLIST_MAX
    ):
        return [str(v) for v in range(int(arg.min), int(arg.max) + 1)], False
    return None


def arg_hint(arg: Arg) -> str:
    """What `arg` takes, in a few words (e.g. "unsigned integer, 0 to 255");
    "" for a string, whose length limit only shows when it's broken."""
    if arg.kind == Kind.STR:
        return ""
    lo, hi = arg.min, arg.max
    unit = " bytes" if arg.kind in (Kind.HEX, Kind.BASE64) else ""
    if arg.exact_len is not None:
        limits = f"exactly {arg.exact_len}{unit}"
    elif lo is not None and hi is not None:
        limits = f"{lo:g} to {hi:g}"
    elif lo is not None:
        limits = f"at least {lo:g}{unit}"
    elif hi is not None:
        limits = f"at most {hi:g}"
    elif arg.max_len is not None:
        limits = f"at most {arg.max_len}{unit}"
    else:
        limits = ""
    return f"{arg.kind}, {limits}" if limits else str(arg.kind)


def arg_default(name: str, index: int) -> str:
    """The value `name`'s arg `index` starts at ("" for none)."""
    # Blob docs: always load into malloc'd memory.
    return "0" if (name, index) == ("exec_blob_from_fs", 1) else ""


def blob_field_hint(field: blob_spec.Field) -> str:
    """What the blob field takes, and its meaning, in a few words."""
    if field.kind == "uint":
        if field.lo is not None and field.hi is not None:
            kind = f"unsigned integer, {field.lo} to {field.hi}"
        else:
            kind = "unsigned integer"
    else:
        kind = "pick any" if field.flags else ""
    return " · ".join(x for x in (kind, field.doc) if x)


def blob_field_picklist(field: blob_spec.Field) -> list[str] | None:
    """The values to pick the blob field from; None for free text."""
    if field.kind == "choice":
        return list(field.choices)
    if (
        field.kind == "uint"
        and field.lo is not None
        and field.hi is not None
        and field.hi - field.lo < PICKLIST_MAX
    ):
        return [str(v) for v in range(field.lo, field.hi + 1)]
    return None


def compose(name: str, values: list[str]) -> str:
    """The telecommand `name` with these argument values."""
    return f"CTS1+{name}({','.join(v.strip() for v in values)})"


BUILT_FIELDS: Final = ("telecommand", "tsexec_start", "resp_fname", "notes")
"""The row fields the builder sets."""


def parse(telecommand: str) -> tuple[str, list[str]] | None:
    """A planner row's telecommand as its name and argument values, to edit
    (None if it isn't a known CTS1+ telecommand). Extra commas go in the last
    argument, so no text is lost (the checks then flag it)."""
    m = re.fullmatch(r"CTS1\+(\w+)\((.*)\)", telecommand.strip().rstrip("!").strip())
    if not m or (spec := TELECOMMANDS.get(m[1])) is None:
        return None
    n = len(spec.args)
    values = m[2].split(",", max(n - 1, 0)) if n and m[2] else []
    return m[1], values + [""] * (n - len(values))


def build_row(  # noqa: PLR0913 -- the builder's fields
    name: str,
    values: list[str],
    *,
    tsexec_start: str,
    resp_fname: str,
    notes: str,
    aos: datetime | None,
    los: datetime | None,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`base` (the row being edited; a new row's defaults if None) with the
    built telecommand: tsexec Start may be relative to the uplink pass
    ("LOS + 50s").

    Raises:
        ValueError: Why it can't be saved (the first problem with each of
            `BUILT_FIELDS`; the row's other fields are the sheet's to check).
    """
    row = (base or plan_ops.FIELD_DEFAULTS) | {
        "telecommand": compose(name, values),
        "tsexec_start": plan_ops.resolve_pass_time(tsexec_start.strip(), aos, los),
        "resp_fname": resp_fname.strip(),
        "notes": notes.strip(),
    }
    bad = plan_ops.invalid_fields(row, los)
    if problems := [why for field, why in bad.items() if field in BUILT_FIELDS]:
        raise ValueError("; ".join(problems))
    return row
