from datetime import UTC, datetime
from pathlib import Path

import pytest
from cts1_mo_tools.cts1_spreadsheet_to_agenda import (
    build_agenda,
    parse_time,
    spreadsheet_file_to_agenda_file,
)

SAMPLE_CSV = (
    Path(__file__).parent
    / "cts1_spreadsheet_to_agenda_templates"
    / "agenda_spreadsheet_template_example.csv"
)
SAMPLE_EXCEL_FILE = (
    Path(__file__).parent
    / "cts1_spreadsheet_to_agenda_templates"
    / "agenda_spreadsheet_template_example.xlsx"
)


def test_agenda_file_from_csv(tmp_path: Path) -> None:
    assert SAMPLE_CSV.is_file()

    output_file = tmp_path / "output.txt"

    spreadsheet_file_to_agenda_file(
        input_file=SAMPLE_CSV,
        output_file=output_file,
        seed=0,
    )

    assert output_file.stat().st_size > 1000


def test_agenda_file_from_xlsx(tmp_path: Path) -> None:
    assert SAMPLE_CSV.is_file()

    output_file = tmp_path / "output.txt"

    spreadsheet_file_to_agenda_file(
        input_file=SAMPLE_CSV,
        output_file=output_file,
        seed=0,
    )

    assert output_file.stat().st_size > 1000


def test_parse_time_accepts_datetimes() -> None:
    pass_start = datetime(2026, 7, 5, 23, 0, tzinfo=UTC)

    expected = datetime(2026, 7, 4, 7, 3, 0, tzinfo=UTC)
    assert parse_time(pass_start, "2026-07-04 07:03:00") == expected
    assert parse_time(pass_start, "2026-07-04T07:03:00") == expected
    assert parse_time(pass_start, "2026-07-04T07:03") == expected


def test_parse_time_time_of_day_rolls_over() -> None:
    pass_start = datetime(2026, 7, 5, 23, 0, tzinfo=UTC)

    assert parse_time(pass_start, "23:30:00") == datetime(
        2026, 7, 5, 23, 30, tzinfo=UTC
    )
    assert parse_time(pass_start, "00:10") == datetime(2026, 7, 6, 0, 10, tzinfo=UTC)


def _row(mode: str, tsexec_start: str, tsexec_end: str = "") -> dict[str, str]:
    return {
        "Mode": mode,
        "tsexec Start (UTC)": tsexec_start,
        "tsexec End (UTC)": tsexec_end,
        "Interval": "1 min" if mode == "Interval" else "",
        "Telecommand": "CTS1+hello_world()!",
        "resp_fname": "",
        "Repeat": "1",
        "Random": "0",
    }


@pytest.mark.parametrize("keyword", ["immediate", "IMMEDIATE", " Immediate "])
def test_immediate_tsexec_omits_tag(keyword: str) -> None:
    pass_start = datetime(2099, 7, 5, 23, 0, tzinfo=UTC)

    agenda = build_agenda(pass_start, [_row("Single", keyword)])

    lines = [line for line in agenda if line.startswith("CTS1+hello_world()@")]
    assert len(lines) == 1
    assert "@tssent=" in lines[0]
    assert "@tsexec=" not in lines[0]


def test_immediate_tsexec_rejected_for_interval() -> None:
    pass_start = datetime(2099, 7, 5, 23, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="immediate"):
        build_agenda(pass_start, [_row("Interval", "immediate", "23:30")])
