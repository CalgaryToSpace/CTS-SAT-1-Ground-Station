import contextlib
import csv
import random
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import openpyxl
import polars as pl
import tyro
from loguru import logger

# Added automatically to every agenda: one copy first, the rest scattered randomly so
# a few seconds of lost link at the start don't drop every copy. Once it runs, the
# satellite rejects any command whose tssent it has already seen, so the repeated
# copies of each other command execute only once. Every copy shares the same tssent.
FIRST_TCMD = "CTS1+config_set_int_var(TCMD_require_unique_tssent,1)!"
FIRST_TCMD_COPIES = 5

_TIME_FORMATS = ("%H:%M:%S", "%H:%M")

# tsexec cell keyword (case-insensitive) meaning "execute on receipt": the @tsexec
# tag is omitted from the command.
TSEXEC_IMMEDIATE_KEYWORD = "immediate"


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def _parse_time_of_day(value: str) -> time:
    for fmt in _TIME_FORMATS:
        with contextlib.suppress(ValueError):
            return datetime.strptime(value, fmt).replace(tzinfo=UTC).time()

    msg = f"Invalid time format: {value}"
    raise ValueError(msg)


def is_immediate(value: str | None) -> bool:
    return value is not None and value.strip().lower() in (
        "0",
        TSEXEC_IMMEDIATE_KEYWORD,
    )


def parse_time(
    pass_start: datetime,
    value: str | None,
) -> datetime | None:
    """Parse a tsexec cell into a UTC datetime.

    Accepts either a full datetime ("YYYY-MM-DD HH:MM[:SS]" or
    "YYYY-MM-DDTHH:MM[:SS]"), used as-is, or a bare time of day, which is placed
    on pass_start's date and rolled over to the next day if it's before pass_start.
    """
    if value is None:
        return None

    value = value.strip()

    if value.lower() in ("", "nan"):
        return None

    date_and_time = re.split(r"[ T]", value, maxsplit=1)
    if len(date_and_time) == 2:  # noqa: PLR2004
        date_part, time_part = date_and_time
        try:
            parsed_date = date.fromisoformat(date_part)
        except ValueError as exc:
            msg = f"Invalid date in datetime: {value}"
            raise ValueError(msg) from exc

        return datetime.combine(
            parsed_date, _parse_time_of_day(time_part.strip()), tzinfo=UTC
        )

    parsed_time = _parse_time_of_day(value)
    candidate = datetime(
        pass_start.year,
        pass_start.month,
        pass_start.day,
        parsed_time.hour,
        parsed_time.minute,
        parsed_time.second,
        tzinfo=UTC,
    )

    if candidate < pass_start:
        candidate += timedelta(days=1)

    return candidate


def epoch_ms(dt: datetime | None) -> int:
    if dt is None:
        return 0
    return int(dt.timestamp() * 1000)


def parse_interval(text: str | None) -> timedelta | None:
    if not text:
        return None

    number, units = str(text).strip().lower().split()
    value = float(number)

    if units.startswith("sec"):
        return timedelta(seconds=value)

    if units.startswith("min"):
        return timedelta(minutes=value)

    msg = f"Unknown interval format: {text}"
    raise ValueError(msg)


def parse_repeat_random(value: str | None, cmd: str) -> int:
    # Empty value check
    if value is None or value.strip() == "":
        logger.warning(f"Empty repeat or random value for command {cmd}. Default: 0.")

    # Negative value check
    elif float(value.strip()) < 0:
        logger.warning(
            f"Negative repeat or random value for command {cmd}. Default: 0."
        )

    # Non-integer value check
    elif not float(value.strip()).is_integer():
        logger.warning(
            f"Non-integer repeat or random value for command {cmd} was truncated."
        )

    return to_int(value)


def to_int(value: str | None, default: int = 0) -> int:
    text = "" if value is None else str(value).strip()

    if not text or text.lower() == "nan":
        return default

    return int(float(text))


def substitute(text: str | None, pass_start: datetime) -> str:
    if text is None:
        return ""

    # Replace DATE placeholder.
    return text.replace("{DATE}", pass_start.date().isoformat())


TSSENT_RE = re.compile(r"@tssent=(\d+)")
TSEXEC_RE = re.compile(r"@tsexec=(\d+)")


def format_epoch_ms(ms_text: str) -> str:
    dt = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=int(ms_text))
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def annotate_readable(line: str) -> str:
    """Prefix a command line with human-readable UTC times for @tssent=/@tsexec="""
    tssent_match = TSSENT_RE.search(line)
    tsexec_match = TSEXEC_RE.search(line)

    if not tssent_match and not tsexec_match:
        return line

    parts: list[str] = []

    if tssent_match:
        parts.append(f"tssent: {format_epoch_ms(tssent_match.group(1))}")

    if tsexec_match:
        parts.append(f"tsexec: {format_epoch_ms(tsexec_match.group(1))}")

    return " | ".join(parts) + " | " + line


def format_command(
    command: str,
    tssent: datetime,
    tsexec: datetime | None,
    resp_fname: str,
) -> str:
    """Format a command line. A tsexec of None omits the @tsexec tag."""
    command = command.strip().rstrip("!").strip()

    line = f"{command}@tssent={epoch_ms(tssent)}"

    if tsexec is not None:
        line += f"@tsexec={epoch_ms(tsexec)}"

    if resp_fname:
        line += f"@resp_fname={resp_fname}"

    return line + "!"


# ---------------------------------------------------------------------
# Spreadsheet Loader
# ---------------------------------------------------------------------


def _parse_pass_start(start_utc_value: str | None) -> datetime:
    """Resolve the pass's exact start datetime, used as the anchor for
    the midnight-rollover logic in parse_time.
    """
    if not start_utc_value or not start_utc_value.strip():
        msg = "Start UTC value not found."
        raise ValueError(msg)

    try:
        parsed = datetime.fromisoformat(start_utc_value.strip())
    except ValueError as exc:
        msg = f"Could not parse Start UTC value: {start_utc_value!r}"
        raise ValueError(msg) from exc

    if not parsed.tzinfo:
        parsed = parsed.replace(tzinfo=UTC)

    if parsed <= datetime.now(UTC):
        logger.warning(f"Start UTC value is in the past: {parsed.isoformat()}")

    return parsed


def _normalize_header(text: str) -> str:
    return " ".join(text.split())


def _cell_to_str(value: object) -> str:
    """Stringify a raw openpyxl cell value."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _read_raw_rows(path: Path) -> list[list[str]]:
    if path.suffix.lower() == ".xlsx":
        workbook = openpyxl.load_workbook(path, data_only=True, read_only=True)
        worksheet = workbook.active

        if worksheet is None:
            return []

        return [
            [_cell_to_str(cell) for cell in row]
            for row in worksheet.iter_rows(values_only=True)
        ]

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


@dataclass
class _HeaderInfo:
    row: int
    col: int
    start_utc_value: str | None


def _find_header(rows: list[list[str]]) -> _HeaderInfo:
    """Scan rows for the "Start UTC" label and the "Mode" header"""
    start_utc_value: str | None = None

    for i, row in enumerate(rows):
        if not row:
            continue

        for j, cell in enumerate(row):
            label = _normalize_header(str(cell).strip())

            if (
                label.lower() == "start utc"
                and start_utc_value is None
                and j + 1 < len(row)
            ):
                start_utc_value = row[j + 1]
            elif label == "Mode":
                return _HeaderInfo(i, j, start_utc_value)

    msg = "Could not locate command table."
    raise ValueError(msg)


def _extract_commands(
    rows: list[list[str]],
    header: _HeaderInfo,
) -> list[dict[str, str]]:
    headers = [_normalize_header(c.strip()) for c in rows[header.row][header.col :]]
    commands: list[dict[str, str]] = []

    for row in rows[header.row + 1 :]:
        sliced = row[header.col :]

        if not any(str(x).strip() for x in sliced):
            continue

        sliced = sliced + [""] * (len(headers) - len(sliced))
        commands.append(dict(zip(headers, sliced, strict=False)))

    return commands


def load_sheet(path: Path) -> tuple[datetime, list[dict[str, str]]]:
    rows = _read_raw_rows(path)
    header = _find_header(rows)

    pass_start = _parse_pass_start(header.start_utc_value)

    return pass_start, _extract_commands(rows, header)


# ---------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------


@dataclass
class _RowContext:
    row: dict[str, str]
    pass_start: datetime
    cmd: str
    resp: str


@dataclass
class _TimestampState:
    tssent: datetime


def _build_single_entries(
    ctx: _RowContext,
    repeat: int,
    random_repeat: int,
    state: _TimestampState,
) -> tuple[list[tuple[int, str]], list[str]]:
    state.tssent += timedelta(seconds=1)

    """Schedule custom tsexec values"""
    tsexec_value = ctx.row["tsexec Start (UTC)"]
    tsexec: datetime | None = None
    if not is_immediate(tsexec_value):
        tsexec = parse_time(ctx.pass_start, tsexec_value)
        if tsexec is None:
            msg = f"Missing tsexec for {ctx.cmd}"
            raise ValueError(msg)
        if tsexec <= datetime.now(UTC):
            logger.warning(f"tsexec for {ctx.cmd} is in the past: {tsexec.isoformat()}")

    command = format_command(ctx.cmd, state.tssent, tsexec, ctx.resp)

    entries = [(epoch_ms(state.tssent), command) for _ in range(repeat)]
    random_entries = [command for _ in range(random_repeat)]

    return entries, random_entries


def _build_interval_entries(
    ctx: _RowContext,
    state: _TimestampState,
) -> list[tuple[int, str]]:
    state.tssent += timedelta(seconds=1)

    if is_immediate(ctx.row["tsexec Start (UTC)"]) or is_immediate(
        ctx.row["tsexec End (UTC)"]
    ):
        msg = (
            f'"{TSEXEC_IMMEDIATE_KEYWORD}" is only allowed for single-mode commands, '
            f"not interval mode: {ctx.cmd}"
        )
        raise ValueError(msg)

    tsexec_start = parse_time(ctx.pass_start, ctx.row["tsexec Start (UTC)"])
    tsexec_end = parse_time(ctx.pass_start, ctx.row["tsexec End (UTC)"])
    interval = parse_interval(ctx.row["Interval"])

    if tsexec_start is None or tsexec_end is None or interval is None:
        msg = f"Interval missing for {ctx.cmd}"
        raise ValueError(msg)

    if tsexec_start <= datetime.now(UTC):
        logger.warning(
            f"tsexec start for {ctx.cmd} is in the past: {tsexec_start.isoformat()}"
        )

    if tsexec_end <= datetime.now(UTC):
        logger.warning(
            f"tsexec end for {ctx.cmd} is in the past: {tsexec_end.isoformat()}"
        )

    entries: list[tuple[int, str]] = []
    current = tsexec_start

    while current <= tsexec_end:
        command = format_command(ctx.cmd, state.tssent, current, ctx.resp)
        entries.append((epoch_ms(current), command))
        current += interval
        state.tssent += timedelta(seconds=1)

    return entries


def _build_first_command(pass_start: datetime) -> str:
    """FIRST_TCMD with tssent = pass_start (no spreadsheet row uses it, since rows
    start at pass_start + 1 s), executing immediately.
    """
    return format_command(FIRST_TCMD, pass_start, datetime(1970, 1, 1, tzinfo=UTC), "")


def build_agenda(
    pass_start: datetime,
    rows: list[dict[str, str]],
) -> list[str]:

    agenda: list[
        tuple[int, str]
    ] = []  # Tuple of (epoch_ms of tssent, the formatted command line)
    random_commands: list[str] = []

    state = _TimestampState(pass_start)

    for row in rows:
        mode = row["Mode"].strip().lower()
        cmd = substitute(row["Telecommand"], pass_start)
        resp = substitute(row["resp_fname"], pass_start)

        ctx = _RowContext(
            row=row,
            pass_start=pass_start,
            cmd=cmd,
            resp=resp,
        )

        if mode == "single":
            repeat = parse_repeat_random(row["Repeat"], cmd)
            random_repeat = parse_repeat_random(row["Random"], cmd)
            entries, random_entries = _build_single_entries(
                ctx, repeat, random_repeat, state
            )
            agenda.extend(entries)
            random_commands.extend(random_entries)

        elif mode == "interval":
            agenda.extend(_build_interval_entries(ctx, state))
            if (row["Repeat"].strip() != "") or (row["Random"].strip() != ""):
                logger.warning(
                    f"Repeat and random values are ignored for interval mode for"
                    f" command {cmd}."
                )
        else:
            msg = "Invalid Mode (Options: Single or Interval)"
            raise ValueError(msg)

    agenda.sort(key=lambda x: x[0])

    lines = [cmd for _, cmd in agenda]

    first_command = _build_first_command(pass_start)
    random_commands.extend([first_command] * (FIRST_TCMD_COPIES - 1))

    for cmd in random_commands:
        lines.insert(random.randint(0, len(lines)), cmd)  # noqa: S311

    return [first_command, *lines]


def build_summary_comment(rows: list[dict[str, Any]]) -> str:
    """Render a dataframe preview of the input file's commands, commented out
    with a leading "#" on every line so it can be prepended to the agenda.
    """
    df = pl.DataFrame(rows)

    df = df.drop([col for col in df.columns if len(col.strip()) <= 1])

    df = df.with_columns(
        # Shorten the Telecommand column.
        pl.col("Telecommand").str.strip_prefix("CTS1+").str.strip_suffix("!")
    )

    with pl.Config(
        ascii_tables=True,
        tbl_rows=-1,  # Show all rows.
        tbl_cols=-1,  # Show all columns.
        tbl_width_chars=400,  # Allow table to be extra wide.
        tbl_hide_dataframe_shape=True,  # Hide the row/column count prefix.
        fmt_str_lengths=180,  # Allow each column up to 180 characters.
    ):
        table_text = str(df)

    output_comment = "\n".join(f"# {line}" for line in table_text.splitlines())

    output_comment += "\n\n"

    return output_comment


def default_agenda_filename(uplink_start: datetime) -> str:
    """Default output file path if not provided, using Start UTC time (local time)."""

    uplink_start_local = uplink_start.astimezone(ZoneInfo("America/Edmonton"))

    return uplink_start_local.strftime("%Y-%m-%d-T%H%ML_agenda.txt")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


def spreadsheet_file_to_agenda_file(
    input_file: Path,
    output_file: Path | None = None,
    seed: int | None = None,
    *,
    readable: bool = False,
    summary_table: bool = True,
) -> None:
    """Generate an agenda file from a spreadsheet.

    Parameters
    ----------
    input_file : Path
        The path to the spreadsheet file.
    output_file : Path | None, default=None
        The path to the output file. If None, a default path with the Start UTC time
        located in cts1_agenda_files will be used.
    seed : int | None, default=None
        The random seed to use. If None, a random seed will be used.
    readable : bool, default=False
        Whether to generate a readable version of the agenda, in addition to the normal
        agenda.
    summary_table : bool
        Whether to include a summary table of the commands in the output file as a
        comment.
    """
    if seed is not None:
        random.seed(seed)

    pass_start, rows = load_sheet(input_file)

    # Default output file path if not provided, using Start UTC time.
    if output_file is None:
        output_file = Path(
            "packages/cts1_mo_tools/src/cts1_mo_tools/cts1_agenda_files"
        ) / default_agenda_filename(pass_start)
    elif Path(output_file).is_dir():
        # If the output file is a directory, use the default filename.
        output_file = Path(output_file) / default_agenda_filename(pass_start)

    agenda = build_agenda(pass_start, rows)

    summary_comment = build_summary_comment(rows) + "\n\n" if summary_table else ""

    output_file.write_text(
        summary_comment + "\n".join(agenda) + "\n",
        encoding="utf-8",
    )

    if Path(output_file).suffix != ".txt":
        logger.warning(
            "Output file is not a valid .txt file. "
            "Please create the agenda again or rename the file with a .txt extension."
        )

    print(f"Generated {len(agenda)} commands → {output_file}")  # noqa: T201

    if readable:
        readable_path = output_file.with_stem(f"{output_file.stem}_readable")
        readable_lines = [annotate_readable(line) for line in agenda]
        readable_path.write_text(
            summary_comment + "\n".join(readable_lines) + "\n",
            encoding="utf-8",
        )

        print(f"Saved readable version → {readable_path}")  # noqa: T201


def main() -> None:
    tyro.cli(spreadsheet_file_to_agenda_file)


if __name__ == "__main__":
    main()
