"""Check an agenda (or single telecommands) against what the flight firmware
accepts, before uplinking it line-by-line with simple_sat_ops.

Beyond simple_sat_ops' `agenda_check` (framing, name, argument count and
type), this checks each argument's range and allowed values, config variable
names, blob arguments, the suffix tags, and agenda-wide rules: repeated
`@tssent`s, and the firmware's 750-entry agenda and tssent memory.

The rules are in `telecommand_spec` and `blob_spec`.
"""

from __future__ import annotations

__all__ = ["Issue", "validate_agenda", "validate_telecommand"]

import base64
import binascii
import difflib
import hashlib
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path  # noqa: TC003 -- tyro reads it at runtime.
from typing import Final

import tyro

from cts1_mo_tools.telecommand_spec import (
    ARGS_MAX_LEN,
    FIRMWARE_TAG,
    TELECOMMANDS,
    Arg,
    Issue,
    Kind,
    Readiness,
)

PREFIX: Final = "CTS1+"
SSO_PREFIX: Final = "SSO+"
SSO_COMMANDS: Final = ("sync_sat_time_to_ground", "ping_ax100")
RF_MAX_LEN: Final = 215  # simple_sat_ops' TCMD_RF_MAX_LEN: what the AX100 uplinks.
RESP_FNAME_MAX_LEN: Final = 63  # TCMD_MAX_RESP_FNAME_LEN, less the NUL.
AGENDA_SIZE: Final = 750  # TCMD_AGENDA_SIZE
TSSENT_MEMORY: Final = 750  # TCMD_TIMESTAMP_RECORD_SIZE
DANGEROUS_SUBSTRINGS: Final = ("default_tcmd_agenda.txt",)
TAGS: Final = ("tssent", "tsexec", "resp_fname", "sha256")

_UINT_RE: Final = re.compile(r"\d{1,19}")
_INT_RE: Final = re.compile(r"-?\d+")
_DOUBLE_RE: Final = re.compile(r"-?\d+(\.\d+)?")
_HEX_RE: Final = re.compile(r"[0-9A-Fa-f]{2}([ _]*[0-9A-Fa-f]{2})*")
_BASE64_RE: Final = re.compile(
    r"([A-Za-z0-9+/_-]{4})*([A-Za-z0-9+/_-]{2}(==|[A-Za-z0-9+/_-]=))?"
)
_RESP_FNAME_RE: Final = re.compile(r"[A-Za-z0-9_./-]+")
_NAME_RE: Final = re.compile(r"[A-Za-z0-9_]*")
_INLINE_COMMENT_RE: Final = re.compile(r"\s+#.*$")
_INT64: Final = 2**63
_TSSENT_0: Final = "rejected when TCMD_require_unique_tssent=1"
_NO_TSSENT_NEEDED: Final = (
    SSO_PREFIX,
    f"{PREFIX}config_set_int_var(TCMD_require_unique_tssent,",
)


def _fmt(x: float) -> str:
    return str(int(x)) if x == int(x) else str(x)


def _range_issue(value: float, arg: Arg) -> str | None:
    lo, hi = arg.min, arg.max
    if lo is not None and hi is not None and not lo <= value <= hi:
        return f"must be {_fmt(lo)} to {_fmt(hi)}"
    if lo is not None and value < lo:
        return f"must be at least {_fmt(lo)}"
    if hi is not None and value > hi:
        return f"must be at most {_fmt(hi)}"
    return None


def _check_number(arg: Arg, raw: str) -> str | None:
    pattern = {Kind.UINT: _UINT_RE, Kind.INT: _INT_RE, Kind.DOUBLE: _DOUBLE_RE}
    if not pattern[arg.kind].fullmatch(raw):
        return f"{raw!r} isn't a valid {arg.kind} (no spaces, '+' or exponents)"
    number = float(raw) if arg.kind == Kind.DOUBLE else int(raw)
    if arg.kind == Kind.INT and not -_INT64 <= number < _INT64:
        return f"{raw} doesn't fit in 64 bits"
    return _range_issue(number, arg)


def _check_str(arg: Arg, value: str) -> str | None:
    if arg.max_len is not None and len(value) > arg.max_len:
        return f"at most {arg.max_len} chars, got {len(value)}"
    if arg.choices and value.lower() not in {c.lower() for c in arg.choices}:
        close = difflib.get_close_matches(value, arg.choices, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        if len(arg.choices) <= 12:  # noqa: PLR2004 -- else, too long to list.
            return f"{value!r} isn't one of: {', '.join(arg.choices)}{hint}"
        return f"{value!r} isn't an allowed value{hint}"
    return None


def _byte_count(kind: Kind, value: str) -> int | str:
    """How many bytes `value` encodes, or why it's not valid `kind`."""
    if kind == Kind.HEX:
        if not _HEX_RE.fullmatch(value):
            return f"{value!r} isn't hex bytes (digit pairs, maybe ' '/'_' between)"
        return len(re.sub(r"[ _]", "", value)) // 2
    chunks = value.split(" ")
    if not all(_BASE64_RE.fullmatch(c) for c in chunks):
        return f"{value!r} isn't base64 (spaces only between groups of 4 chars)"
    joined = "".join(chunks).replace("-", "+").replace("_", "/")
    try:
        return len(base64.b64decode(joined, validate=True))
    except binascii.Error:
        return f"{value!r} isn't valid base64 (bad '=' padding?)"


def check_arg(arg: Arg, raw: str) -> str | None:
    """Why the firmware would reject (or misread) `raw` for `arg`, if it would."""
    if arg.kind in (Kind.UINT, Kind.INT, Kind.DOUBLE):
        return _check_number(arg, raw)  # Numbers aren't trimmed.
    value = raw if arg.whole else raw.strip(" \t")
    if arg.kind == Kind.STR:
        return _check_str(arg, value)
    return _check_bytes(arg, value)


def _check_bytes(arg: Arg, value: str) -> str | None:
    n_bytes = _byte_count(arg.kind, value)
    if isinstance(n_bytes, str):
        return n_bytes
    if arg.exact_len is not None and n_bytes != arg.exact_len:
        return f"must be exactly {arg.exact_len} bytes, got {n_bytes}"
    if arg.min is not None and n_bytes < arg.min:
        return f"must be at least {_fmt(arg.min)} bytes, got {n_bytes}"
    if arg.max_len is not None and n_bytes > arg.max_len:
        return f"at most {arg.max_len} bytes, got {n_bytes}"
    return None


@dataclass(frozen=True)
class Parsed:
    """The parts of a telecommand line that span lines in an agenda."""

    name: str
    command: str
    """Everything up to the closing `)`: what the `@sha256` hashes."""
    tags: dict[str, str]


def _check_tags(tail: str) -> tuple[dict[str, str], list[Issue]]:
    issues: list[Issue] = []
    tags: dict[str, str] = {}
    leading, *parts = tail.split("@")
    if leading.strip():
        issues.append(Issue.warning(f"{leading!r} after ')' is ignored"))
    for part in parts:
        key, eq, value = part.partition("=")
        if not eq or key not in TAGS:
            close = difflib.get_close_matches(key, TAGS, n=1)
            hint = f" (did you mean @{close[0]}=?)" if close else ""
            issues.append(
                Issue.error(f"unknown tag '@{part}'{hint}: the satellite ignores it")
            )
        elif key in tags:
            issues.append(
                Issue.error(f"@{key}= given twice: the satellite uses the first")
            )
        else:
            # A '#' also ends a tag's value; the satellite ignores the rest.
            tags[key], hashed, ignored = value.partition("#")
            if hashed:
                issues.append(Issue.warning(f"'#{ignored}' after @{key}= is ignored"))
    issues += [
        Issue.error(f"@{key}={tags[key]!r} must be 1-19 digits (Unix ms)")
        for key in ("tssent", "tsexec")
        if key in tags and not _UINT_RE.fullmatch(tags[key])
    ]
    if "tssent" in tags and tags["tssent"].strip("0") == "":
        issues.append(Issue.error(f"@tssent=0 is {_TSSENT_0}"))
    fname = tags.get("resp_fname")
    if fname is not None and not (
        _RESP_FNAME_RE.fullmatch(fname) and len(fname) <= RESP_FNAME_MAX_LEN
    ):
        issues.append(
            Issue.error(
                f"@resp_fname: 1-{RESP_FNAME_MAX_LEN} chars of A-Z a-z 0-9 _ . - /"
            )
        )
    return tags, issues


def _parse(line: str) -> tuple[Parsed | None, list[Issue]]:  # noqa: C901, PLR0911, PLR0912
    issues: list[Issue] = []
    if len(line) > RF_MAX_LEN:
        issues.append(
            Issue.error(
                f"{len(line)} chars long: over the {RF_MAX_LEN}-char uplink limit"
            )
        )
    issues += [
        Issue.error(f"contains {s!r}: never uplink this")
        for s in DANGEROUS_SUBSTRINGS
        if s in line
    ]

    if line.startswith(SSO_PREFIX):
        m = re.fullmatch(r"SSO\+(\w*)\(\)(.*)!", line)
        if not m or m[1] not in SSO_COMMANDS:
            issues.append(
                Issue.error(
                    f"SSO+ lines are {' or '.join(f'SSO+{c}()!' for c in SSO_COMMANDS)}"
                )
            )
            return None, issues
        tags, tag_issues = _check_tags(m[2])
        return Parsed(f"SSO+{m[1]}", f"SSO+{m[1]}()", tags), issues + tag_issues
    if not line.startswith(PREFIX):
        close = (
            " (it's case-sensitive)" if line.upper().startswith(PREFIX.upper()) else ""
        )
        return None, [*issues, Issue.error(f"must start with {PREFIX!r}{close}")]

    rest = line[len(PREFIX) :]
    if rest.count("!") != 1:
        what = "has no" if "!" not in rest else "has more than one"
        return None, [
            *issues,
            Issue.error(f"{what} '!': a telecommand ends with exactly one '!'"),
        ]
    if not line.endswith("!"):
        issues.append(Issue.warning("text after the '!' is ignored"))
    name = m.group() if (m := _NAME_RE.match(rest)) else ""
    if not rest[len(name) :].startswith("("):
        return None, [
            *issues,
            Issue.error(f"expected '(' right after the name {name!r}"),
        ]
    spec = TELECOMMANDS.get(name)
    if spec is None:
        close = difflib.get_close_matches(name.lower(), TELECOMMANDS, n=1)
        hint = f" (did you mean {close[0]!r}?)" if close else ""
        return None, [*issues, Issue.error(f"unknown telecommand {name!r}{hint}")]
    open_idx = len(PREFIX) + len(name)
    close_idx = line.find(")", open_idx)
    bang_idx = line.index("!", len(PREFIX))
    if close_idx < 0 or close_idx > bang_idx:
        return None, [*issues, Issue.error("missing ')' before the '!'")]
    args_str = line[open_idx + 1 : close_idx]
    tags, tag_issues = _check_tags(line[close_idx + 1 : bang_idx])
    issues += tag_issues
    parsed = Parsed(name, line[: close_idx + 1], tags)

    if "sha256" in tags:
        want = hashlib.sha256(parsed.command.encode()).hexdigest()
        if tags["sha256"].lower() != want:
            issues.append(Issue.error(f"@sha256 doesn't match: it should be {want}"))
    if spec.readiness != Readiness.OPERATION and name != "exec_blob_from_fs":
        issues.append(Issue.warning(f"readiness level is {spec.readiness.name}"))
    if len(args_str) > ARGS_MAX_LEN:
        return parsed, [
            *issues,
            Issue.error(
                f"args are {len(args_str)} chars: over the {ARGS_MAX_LEN}-char limit"
            ),
        ]

    n = len(spec.args)
    got = 0 if args_str == "" else args_str.count(",") + 1
    if got != n:
        names = "; ".join(a.doc for a in spec.args)
        hint = " (no ',' inside an argument)" if got > n else ""
        return parsed, [
            *issues,
            Issue.error(
                f"takes {n} args, got {got}{hint}" + (f": {names}" if n else "")
            ),
        ]
    values = args_str.split(",") if n else []

    arg_errors = [
        Issue.error(f"arg {i} ({arg.doc}): {why}")
        for i, (arg, value) in enumerate(zip(spec.args, values, strict=True))
        if (why := check_arg(arg, value))
    ]
    issues += arg_errors
    if spec.check and not arg_errors:
        issues += spec.check(values)
    return parsed, issues


def validate_telecommand(line: str) -> list[Issue]:
    """The problems with one telecommand line (without comments)."""
    return _parse(line)[1]


def strip_comment(line: str) -> str:
    """The telecommand in an agenda line, as simple_sat_ops reads it: `#`
    starts a comment at the line's start or after whitespace."""
    line = line.strip()
    return "" if line.startswith("#") else _INLINE_COMMENT_RE.sub("", line)


def _timing_issues(tssent: str | None, tsexec: str, now_ms: int | None) -> list[Issue]:
    issues: list[Issue] = []
    if tssent and tssent.isdigit() and int(tsexec) < int(tssent):
        issues.append(Issue.warning("@tsexec is before @tssent: runs on arrival"))
    if now_ms is not None and int(tsexec) < now_ms:
        issues.append(Issue.warning("@tsexec is in the past: runs on arrival"))
    return issues


def validate_agenda(text: str, now_ms: int | None = None) -> list[tuple[int, Issue]]:
    """The problems with each line (1-based line number; 0 for the whole
    agenda) of an agenda. With `now_ms`, also flags `@tsexec`s in the past.
    """
    found: list[tuple[int, Issue]] = []
    first_line_for_tssent: dict[str, tuple[int, str]] = {}
    scheduled: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = strip_comment(raw)
        if not line:
            continue
        parsed, issues = _parse(line)
        if parsed is not None:
            tssent, tsexec = parsed.tags.get("tssent"), parsed.tags.get("tsexec")
            # Turning TCMD_require_unique_tssent on needs no tssent.
            if tssent is None and not line.startswith(_NO_TSSENT_NEEDED):
                issues.append(Issue.warning(f"no @tssent: {_TSSENT_0}"))
            elif tssent is not None:
                # Repeated copies (for reliability) are fine: one runs.
                first = first_line_for_tssent.setdefault(tssent, (line_no, line))
                if first[1] != line:
                    msg = f"@tssent={tssent} is also line {first[0]}'s, so it's skipped"
                    issues.append(Issue.error(msg))
            if tsexec and tsexec.isdigit():
                scheduled.add(line)
                issues += _timing_issues(tssent, tsexec, now_ms)
        found += [(line_no, i) for i in issues]
    if len(scheduled) > AGENDA_SIZE:
        msg = (
            f"{len(scheduled)} scheduled commands: the satellite's agenda holds"
            f" {AGENDA_SIZE}, then overwrites the oldest"
        )
        found.append((0, Issue.error(msg)))
    if len(first_line_for_tssent) > TSSENT_MEMORY:
        msg = (
            f"{len(first_line_for_tssent)} distinct @tssent values: the satellite"
            f" remembers {TSSENT_MEMORY}, so an older one's copy could run again"
        )
        found.append((0, Issue.warning(msg)))
    return found


def main_cli(agenda: Path, /, *, strict: bool = False, check_past: bool = True) -> int:
    """Validate an agenda (or any file of telecommands, one per line), for
    uplinking line-by-line with simple_sat_ops.

    Args:
        agenda: The agenda file ("-" for stdin).
        strict: Fail on warnings too.
        check_past: Warn about @tsexec times already in the past.
    """
    text = sys.stdin.read() if str(agenda) == "-" else agenda.read_text()
    now_ms = int(time.time() * 1000) if check_past else None
    found = validate_agenda(text, now_ms)
    lines = [
        f"{agenda}:{line_no}: {issue.severity}: {issue.message}"
        for line_no, issue in found
    ]
    errors = sum(i.severity == "error" for _, i in found)
    warnings = len(found) - errors
    lines.append(f"{errors} errors, {warnings} warnings (firmware {FIRMWARE_TAG})")
    sys.stdout.write("\n".join(lines) + "\n")
    return 1 if errors or (strict and warnings) else 0


def main() -> None:
    sys.exit(tyro.cli(main_cli))


if __name__ == "__main__":
    main()
