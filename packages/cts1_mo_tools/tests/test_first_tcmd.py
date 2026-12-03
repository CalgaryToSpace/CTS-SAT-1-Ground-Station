import random
from datetime import UTC, datetime
from pathlib import Path

from cts1_mo_tools.cts1_spreadsheet_to_agenda import (
    FIRST_TCMD,
    FIRST_TCMD_COPIES,
    TSSENT_RE,
    build_agenda,
    format_command,
    load_sheet,
)

SAMPLE_CSV = (
    Path(__file__).parent
    / "cts1_spreadsheet_to_agenda_templates"
    / "agenda_spreadsheet_template_example.csv"
)


def _agendas(sheet: Path) -> list[list[str]]:
    pass_date, pass_start, rows = load_sheet(sheet)
    agendas: list[list[str]] = []
    for seed in range(100):
        random.seed(seed)
        agendas.append(build_agenda(pass_date, pass_start, rows))
    return agendas


def _first_tcmd_lines(lines: list[str]) -> list[str]:
    prefix = FIRST_TCMD.rstrip("!") + "@"
    return [line for line in lines if line.startswith(prefix)]


def _tssents(lines: list[str]) -> set[str]:
    tssents: set[str] = set()
    for line in lines:
        match = TSSENT_RE.search(line)
        assert match is not None, line
        tssents.add(match.group(1))
    return tssents


def test_first_tcmd_is_at_top() -> None:
    _, pass_start, _ = load_sheet(SAMPLE_CSV)

    expected = format_command(
        FIRST_TCMD, pass_start, datetime(1970, 1, 1, tzinfo=UTC), ""
    )

    for seed, lines in enumerate(_agendas(SAMPLE_CSV)):
        assert lines[0] == expected, f"seed {seed}"


def test_first_tcmd_count() -> None:
    for seed, lines in enumerate(_agendas(SAMPLE_CSV)):
        assert len(_first_tcmd_lines(lines)) == FIRST_TCMD_COPIES, f"seed {seed}"


def test_first_tcmd_tssent_all_same() -> None:
    for seed, lines in enumerate(_agendas(SAMPLE_CSV)):
        assert len(_tssents(_first_tcmd_lines(lines))) == 1, f"seed {seed}"
